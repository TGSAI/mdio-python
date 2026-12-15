"""SEG-Y creation utilities."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import secrets
import warnings
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from typing import TYPE_CHECKING
from typing import cast

import numpy as np
from segy.factory import SegyFactory
from segy.standards.fields import binary
from tqdm.auto import tqdm

from mdio.api.io import open_mdio
from mdio.constants import SEGY_INGEST_INCOMPLETE
from mdio.exceptions import MDIOMissingVariableError
from mdio.segy.compat import encode_segy_revision
from mdio.segy.text_header import sanitize_text_header
from mdio.segy.text_header import validate_text_header

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from typing import Any

    import xarray as xr
    from numpy.typing import NDArray
    from segy.schema import SegySpec
    from upath import UPath
    from xarray.core.types import T_Chunks
    from zarr import Group as zarr_Group


logger = logging.getLogger(__name__)


_LOCAL_PROTOCOLS = ("", "file", "local")


def validate_local_output_path(output_path: UPath) -> Path:
    """Resolve a local ``UPath`` to a :class:`Path` and fail fast on invalid targets.

    Args:
        output_path: Universal path pointing to a SEG-Y output target.

    Returns:
        Absolute local :class:`Path`.

    Raises:
        ValueError: If ``output_path`` uses a non-local protocol.
        IsADirectoryError: If a local ``output_path`` points to an existing directory.
        FileNotFoundError: If a local ``output_path`` has a non-existent parent directory.
    """
    if output_path.protocol not in _LOCAL_PROTOCOLS:
        msg = f"SEG-Y output must be a local path, got protocol {output_path.protocol!r}."
        raise ValueError(msg)
    # Workers may have different working directories. Keep the final path component unresolved for replacement.
    output_file = Path(output_path.path).absolute()
    if output_file.is_dir():
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(output_file))
    if not output_file.parent.exists():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(output_file.parent))
    return output_file


@contextlib.contextmanager
def staged_local_segy_path(output_file: Path) -> Iterator[Path]:
    """Yield a sibling staging path and atomically replace ``output_file`` on success.

    Preserves existing destination permissions when overwriting an existing file; new files use
    the process umask.
    """
    existing_mode: int | None = None
    with contextlib.suppress(FileNotFoundError):
        existing_mode = output_file.stat().st_mode & 0o777
    tmp_output = output_file.parent / f".{output_file.name}.{secrets.token_hex(8)}.tmp"
    # Reserve the path exclusively before taking responsibility for cleanup.
    mode = 0o666 if existing_mode is None else 0o600
    fd = os.open(tmp_output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        os.close(fd)
        yield tmp_output
        if existing_mode is not None:
            tmp_output.chmod(existing_mode)
        tmp_output.replace(output_file)
    except BaseException:
        tmp_output.unlink(missing_ok=True)
        raise


def _ensure_exportable_text_header(text_header: str) -> str:
    """Validate the stored text header; repair and warn if it cannot be ASCII-encoded.

    Args:
        text_header: The ``textHeader`` attribute as stored on the MDIO dataset.

    Returns:
        A text header string that satisfies :func:`validate_text_header`.
    """
    try:
        validate_text_header(text_header)
    except ValueError as exc:
        logger.warning("Stored MDIO text header is not exportable as-is and will be repaired: %s", exc)
        return sanitize_text_header(text_header)
    return text_header


def _prepare_export_revision(segy_spec: SegySpec, binary_header: dict[str, int]) -> dict[str, int]:
    """Make MDIO revision keys match the export spec.

    Import always stores ``segy_revision_major`` / ``segy_revision_minor``. The export spec
    may use those names (rev 2+), a single ``segy_revision`` field (rev 1), or neither.
    """
    names = segy_spec.binary_header.names
    # Do not inject rev-1 ``segy_revision`` over rev-2 major/minor — same bytes, customize evicts them.
    if not any(name.startswith("segy_revision") for name in names):
        segy_spec.binary_header.customize(fields=binary.Rev1.SEGY_REVISION.model)
        names = segy_spec.binary_header.names

    # Pack major/minor into the combined 16-bit field only when the spec uses that name.
    if "segy_revision" in names:
        return encode_segy_revision(binary_header)
    return binary_header


def make_segy_factory(spec: SegySpec, binary_header: dict[str, int]) -> SegyFactory:
    """Generate SEG-Y factory from MDIO metadata."""
    sample_interval = binary_header["sample_interval"]
    samples_per_trace = binary_header["samples_per_trace"]
    return SegyFactory(
        spec=spec,
        sample_interval=sample_interval,  # Sample interval is read in from binary header so no scaling here
        samples_per_trace=samples_per_trace,
    )


def prepare_segy_file_headers(
    store: xr.Dataset | zarr_Group,
    segy_spec: SegySpec,
) -> tuple[SegyFactory, dict[str, int], bytes, bytes]:
    """Validate and serialize MDIO SEG-Y textual and binary file headers for export.

    Args:
        store: Opened MDIO dataset or Zarr group containing ``segy_file_header``.
        segy_spec: Target SEG-Y specification for export.

    Returns:
        Tuple of ``(factory, binary_header, text_header_bytes, binary_header_bytes)``.

    Raises:
        RuntimeError: If the SEG-Y ingestion did not finish.
        MDIOMissingVariableError: If ``segy_file_header`` is missing from ``store``.
    """
    if SEGY_INGEST_INCOMPLETE in store.attrs:
        msg = "SEG-Y ingestion is incomplete. Wait for ingestion to finish or re-ingest the source before exporting."
        raise RuntimeError(msg)
    if "segy_file_header" not in store:
        msg = (
            "MDIO does not contain SEG-Y file headers to write to output. "
            "Call mdio.update_segy_file_headers(...) to add textHeader and binaryHeader."
        )
        raise MDIOMissingVariableError(msg)

    file_header = store["segy_file_header"]
    text_header = _ensure_exportable_text_header(cast("str", file_header.attrs["textHeader"]))
    binary_header = _prepare_export_revision(
        segy_spec,
        dict(cast("Mapping[str, int]", file_header.attrs["binaryHeader"])),
    )
    factory = make_segy_factory(spec=segy_spec, binary_header=binary_header)
    return (
        factory,
        binary_header,
        factory.create_textual_header(text_header),
        factory.create_binary_header(binary_header),
    )


def mdio_spec_to_segy(
    segy_spec: SegySpec,
    input_path: UPath,
    output_path: UPath,
    new_chunks: T_Chunks = None,
) -> tuple[xr.Dataset, SegyFactory]:
    """Create SEG-Y file without any traces given MDIO specification.

    This function opens an MDIO file, gets some relevant information for SEG-Y files, then creates
    a SEG-Y file with the specification it read from the MDIO file.

    It then returns the Xarray Dataset instance and SegyFactory for further use.

    Function will attempt to read text, and binary headers information from the MDIO file.
    If these don't exist, the process will fail.

    Args:
        segy_spec: The SEG-Y specification to use for the conversion.
        input_path: Store or URL (and cloud options) for MDIO file.
        output_path: Path to the output SEG-Y file.
        new_chunks: Set in memory chunksize for export or other reasons.

    Returns:
        Opened Xarray Dataset for MDIO file and SegyFactory

    Raises:  # noqa: DOC502
        MDIOMissingVariableError: If MDIO file does not contain SEG-Y headers.
    """
    # NOTE: the warning analysis and the reason for its suppression are here:
    # https://github.com/TGSAI/mdio-python/issues/657
    warn = "The specified chunks separate the stored chunks along dimension"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=warn, category=UserWarning)
        dataset = open_mdio(input_path, chunks=new_chunks)

    factory, _, text_header_bytes, binary_header_bytes = prepare_segy_file_headers(dataset, segy_spec)

    with output_path.open(mode="wb") as fp:
        fp.write(text_header_bytes)
        fp.write(binary_header_bytes)

    return dataset, factory


@dataclass(slots=True)
class SegyPartRecord:
    """Dataclass that holds partial SEG-Y record path and its global index."""

    path: Path
    index: tuple[int, ...]


def serialize_to_segy_stack(  # noqa: PLR0913
    samples: NDArray[Any],
    headers: NDArray[Any],
    live_mask: NDArray[np.bool_],
    record_ndim: int,
    file_root: str,
    segy_factory: SegyFactory,
    block_info: dict[int, dict[str, Any]] | None = None,
) -> NDArray[Any]:
    """Pre-process seismic data for SEG-Y and write partial 2D blocks.

    This function will take numpy arrays for trace samples, headers, and live mask.
    Then it will do the following:
    1. Iterate outer dimensions that are wrapped.
    2. Drop non-live samples and headers.
    3. Combine samples and headers to form a SEG-Y trace.
    4. Write serialized bytes to disk.

    Args:
        samples: Array containing the trace samples.
        headers: Array containing the trace headers.
        live_mask: Array containing the trace live mask.
        record_ndim: First array dimensions to partition the SEGY record.
        file_root: Root directory to write partial SEG-Y files.
        segy_factory: A SEG-Y factory configured to write out with user params.
        block_info: Dask map_blocks reserved kwarg for block indices / shape etc.

    Returns:
        Live mask, as is, for combined blocks (dropped sample dimension).

    Raises:
        ValueError: If required `block_info` is not provided.
    """
    if block_info is None:
        msg = "block_info is required for global index computation."
        raise ValueError(msg)

    # Drop map_blocks padded dim
    live_mask = live_mask[..., 0]
    headers = headers[..., 0]

    # Figure out global chunk origin and shape of chunk
    info = block_info[0]
    block_start = [loc[0] for loc in info["array-location"]]

    if samples.ndim == 2:  # noqa: PLR2004
        # 2D data special case for less disk I/O
        # Shortcut if whole chunk is empty
        if np.count_nonzero(live_mask) == 0:
            return np.array(0, dtype=object)

        samples = samples[live_mask]
        headers = headers[live_mask]

        buffer = segy_factory.create_traces(headers, samples)

        global_index = block_start[0]
        record_id_str = str(global_index)
        record_file_path = Path(file_root) / f"{record_id_str}.bin"
        record_file_path.parent.mkdir(parents=True, exist_ok=True)
        with record_file_path.open(mode="wb") as fp:
            fp.write(buffer)

        record_metadata = SegyPartRecord(
            path=record_file_path,
            index=global_index,
        )
        records_metadata = np.array(record_metadata, dtype=object)

    else:  # 3D+ case where we unwrap first `record_ndim` axes.
        record_shape = samples.shape[:record_ndim]
        records_metadata = np.zeros(shape=record_shape, dtype=object)

        # Shortcut if whole chunk is empty
        if np.count_nonzero(live_mask) == 0:
            return records_metadata

        for rec_index in np.ndindex(record_shape):
            rec_live_mask = live_mask[rec_index]

            if np.count_nonzero(rec_live_mask) == 0:
                continue

            rec_samples = samples[rec_index][rec_live_mask]
            rec_headers = headers[rec_index][rec_live_mask]

            buffer = segy_factory.create_traces(rec_headers, rec_samples)

            global_index = tuple(block_start[i] + rec_index[i] for i in range(record_ndim))
            record_id_str = "/".join(map(str, global_index))
            record_file_path = Path(file_root) / f"{record_id_str}.bin"
            record_file_path.parent.mkdir(parents=True, exist_ok=True)
            with record_file_path.open(mode="wb") as fp:
                fp.write(buffer)

            records_metadata[rec_index] = SegyPartRecord(path=record_file_path, index=global_index)

    return records_metadata


def concat_files(paths: list[Path], progress: bool = False) -> Path:
    """Concatenate files on disk, sequentially in given order.

    This function takes files on disk, and it combines them by
    concatenation. Input files are deleted after merge, so disk
    usage doesn't explode.

    This is only required for disk / on-prem; since object stores
    have their optimized file concatenation implementations.

    Args:
        paths: Paths to the blocks of SEG-Y.
        progress: Enable tqdm progress bar. Default is False.

    Returns:
        Path to the returned file (first one from input).
    """
    first_file = paths.pop(0)
    parts = tqdm(paths, desc="Merging lines") if progress else paths

    with first_file.open(mode="ab+") as first_fp:
        for next_file in parts:
            with next_file.open(mode="rb") as next_fp:
                copyfileobj(next_fp, first_fp)

            Path(next_file).unlink()

    return first_file
