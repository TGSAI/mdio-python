"""Conversion from to MDIO various other formats."""

from __future__ import annotations

from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
from tqdm.dask import TqdmCallback

from mdio.api.io import _normalize_path
from mdio.api.io import open_mdio
from mdio.constants import OBSTORE_CLIENT
from mdio.core.config import MDIOSettings
from mdio.segy._obstore import resolve_mdio_store
from mdio.segy._obstore import resolve_obstore_client
from mdio.segy._shard_exporter import try_stream_to_segy
from mdio.segy.blocked_io import to_segy
from mdio.segy.creation import _LOCAL_PROTOCOLS
from mdio.segy.creation import concat_files
from mdio.segy.creation import mdio_spec_to_segy
from mdio.segy.creation import staged_local_segy_path
from mdio.segy.creation import validate_local_output_path
from mdio.segy.utilities import project_headers_to_segy_spec
from mdio.segy.utilities import segy_export_rechunker

try:
    import distributed
except ImportError:
    distributed = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from segy.schema import SegySpec
    from upath import UPath

    from mdio.api.io import MDIOStore


def _validate_cloud_output(raw_path: UPath | Path | str, output: UPath, client: object) -> None:
    """Fail fast on unsupported remote destinations or ambiguous keys before opening any store."""
    if output.protocol == "memory":
        msg = (
            f"SEG-Y output must be a local path, got protocol {output.protocol!r}. "
            "Cloud output does not support memory:// destinations."
        )
        raise ValueError(msg)
    if client is None or (distributed is not None and isinstance(client, distributed.Client)):
        msg = (
            f"SEG-Y output must be a local path, got protocol {output.protocol!r}. "
            f"Cloud output requires client={OBSTORE_CLIENT!r} and a cloud object key."
        )
        raise ValueError(msg)
    if client != OBSTORE_CLIENT:
        _resolve_export_client(client)
    key_part = output.as_posix().split("://", 1)[-1]
    has_trailing_slash = isinstance(raw_path, str) and raw_path.endswith("/")
    has_dot_segment = any(part in {".", ".."} for part in output.parts)
    if not output.name or "//" in key_part or has_trailing_slash or has_dot_segment:
        msg = (
            f"Invalid cloud SEG-Y object key {raw_path!r}: destination must be a non-empty key "
            "without trailing slashes, empty segments ('//'), or dot segments."
        )
        raise ValueError(msg)


def _resolve_export_client(client: object) -> tuple[bool, distributed.Client | None]:
    """Resolve and validate ``client`` into ``(use_obstore, dask_client)``."""
    if distributed is not None and isinstance(client, distributed.Client):
        return False, client
    return resolve_obstore_client(client), None


def mdio_to_segy(
    segy_spec: SegySpec,
    input_path: UPath | Path | str,
    output_path: UPath | Path | str,
    selection_mask: np.ndarray | None = None,
    client: distributed.Client | Literal["obstore"] | None = None,
) -> None:
    """Convert MDIO file to SEG-Y format.

    We export N-D seismic data to the flattened SEG-Y format used in data transmission.

    The input headers are preserved as is, and will be transferred to the output file.

    Input MDIO can be local or cloud based. Remote SEG-Y output requires ``client="obstore"``.
    It never falls back to local staging. A preflight existence check raises ``FileExistsError``
    if the destination already exists before upload; this does not prevent concurrent writers to
    the same key (use unique object keys).
    Local exports raise ``RuntimeError`` if the staged file size is incorrect.

    A `selection_mask` can be provided (same shape as spatial grid) to export a subset.

    Args:
        segy_spec: The SEG-Y specification to use for the conversion.
        input_path: MDIO path with storage options for the selected backend.
        output_path: Local SEG-Y file or a new cloud object with native storage options.
        selection_mask: Boolean array selecting traces. A shape mismatch or a selection
            with no live traces raises ``ValueError``.
        client: Execution/storage client. ``None`` (default) uses the fsspec backend with Dask's
            local threaded scheduler. Pass ``"obstore"`` to opt into the experimental direct
            streaming exporter for chunked or sharded Zarr v3 stores (raises ``ImportError``
            if obstore is not installed). Cloud paths use native obstore
            options even when the layout requires a fallback to Dask. Pass a Dask
            ``distributed.Client`` to export across a distributed cluster. The driver and
            all workers must share the output directory at the same absolute path.
            Unsupported string identifiers raise ``ValueError``.

    Raises:
        ValueError: if the destination, input layout, client or mask is unsupported.

    Examples:
        To export an existing local MDIO file to SEG-Y we use the code snippet below. This will
        export the full MDIO (without padding) to SEG-Y format.

        >>> from upath import UPath
        >>> from mdio import mdio_to_segy
        >>>
        >>> input_path = UPath("prefix2/file.mdio")
        >>> output_path = UPath("prefix/file.segy")
        >>> mdio_to_segy(input_path, output_path)
    """
    output = _normalize_path(output_path)
    local_output_path = validate_local_output_path(output) if output.protocol in _LOCAL_PROTOCOLS else None
    if local_output_path is None:
        _validate_cloud_output(output_path, output, client)
    input_path = _normalize_path(input_path)
    use_obstore, dask_client = _resolve_export_client(client)
    input_store = resolve_mdio_store(input_path, read_only=True) if use_obstore else input_path

    if local_output_path is None:
        if try_stream_to_segy(segy_spec, input_store, output, selection_mask) is None:
            msg = "Cloud SEG-Y output requires an MDIO array eligible for direct obstore export."
            raise ValueError(msg)
        return

    with staged_local_segy_path(local_output_path) as staged_path:
        expected_bytes = None
        if use_obstore:
            expected_bytes = try_stream_to_segy(
                segy_spec=segy_spec,
                input_path=input_store,
                output_path=staged_path,
                selection_mask=selection_mask,
            )
        if expected_bytes is None:
            with TemporaryDirectory(dir=staged_path.parent) as tmp_dir:
                expected_bytes = _export_with_dask(
                    segy_spec, input_store, _normalize_path(staged_path), selection_mask, dask_client, tmp_dir
                )

        _verify_staged_size(staged_path, expected_bytes, distributed_export=dask_client is not None)


def _verify_staged_size(staged_path: Path, expected_bytes: int, *, distributed_export: bool) -> None:
    """Check the driver's view of the file before replacing the destination."""
    actual_bytes = staged_path.stat().st_size
    if actual_bytes != expected_bytes:
        msg = f"Staged SEG-Y byte count mismatch for {staged_path}: expected {expected_bytes}, got {actual_bytes}."
        if distributed_export:
            msg += " The driver and all Dask workers must share the output directory at the same absolute path."
        raise RuntimeError(msg)


def _export_with_dask(  # noqa: PLR0913
    segy_spec: SegySpec,
    input_path: MDIOStore,
    output_path: UPath,
    selection_mask: np.ndarray | None,
    dask_client: distributed.Client | None,
    tmp_dir: str,
) -> int:
    """Write the SEG-Y headers and selected trace blocks and return the expected file size in bytes."""
    settings = MDIOSettings()

    # First we open with vanilla zarr backend and then get some info
    # We will re-open with `new_chunks` and Dask later in mdio_spec_to_segy
    dataset = open_mdio(input_path)

    default_variable_name = dataset.attrs["attributes"]["defaultVariableName"]
    amplitude = dataset[default_variable_name]
    chunks = amplitude.encoding["preferred_chunks"]
    sizes = amplitude.sizes
    dtype = amplitude.dtype
    new_chunks = segy_export_rechunker(chunks, sizes, dtype)

    creation_args = (segy_spec, input_path, output_path, new_chunks)

    if dask_client is not None:
        dataset, segy_factory = dask_client.submit(mdio_spec_to_segy, *creation_args).result()
        compute_kwargs: dict[str, object] = {"scheduler": dask_client}
    else:
        dataset, segy_factory = mdio_spec_to_segy(*creation_args)
        compute_kwargs = {"scheduler": "threads", "num_workers": settings.export_cpus}

    trace_mask = dataset["trace_mask"]
    if selection_mask is not None:
        if trace_mask.shape != selection_mask.shape:
            msg = "Selection mask and trace mask shapes do not match."
            raise ValueError(msg)
        trace_mask = trace_mask & selection_mask

    trace_mask = trace_mask.compute(**compute_kwargs)
    # This handles the case if we are skipping a whole block.
    live_traces = int(trace_mask.sum().item())
    if live_traces == 0:
        msg = "No traces will be written out. Live mask is empty."
        raise ValueError(msg)

    # Find rough dim limits, so we don't unnecessarily hit disk / cloud store.
    # Typically, gets triggered when there is a selection mask
    dim_slices = {}
    dim_live_indices = np.nonzero(trace_mask.values)
    for dim_name, dim_live in zip(trace_mask.dims, dim_live_indices, strict=True):
        start = dim_live.min().item()
        stop = dim_live.max().item() + 1
        dim_slices[dim_name] = slice(start, stop)

    samples = dataset[default_variable_name].isel(dim_slices).data
    projected_headers = project_headers_to_segy_spec(dataset["headers"].isel(dim_slices).data, segy_spec)
    # Serialize the same snapshot used for the bounds and count, aligned to the sliced sample blocks.
    live_mask: da.Array = da.from_array(  # type: ignore[no-untyped-call]
        trace_mask.isel(dim_slices).data, chunks=samples.chunks[:-1], name=False
    )

    with TqdmCallback(desc="Unwrapping MDIO Blocks"):
        block_records = to_segy(
            samples=samples,
            headers=projected_headers,
            live_mask=live_mask,
            segy_factory=segy_factory,
            file_root=tmp_dir,
        )

        records: np.ndarray = block_records.compute(**compute_kwargs)  # type: ignore[no-untyped-call]

    ordered_files = [rec.path for rec in records.ravel() if rec != 0]
    ordered_files = [output_path] + ordered_files

    if dask_client is not None:
        _ = dask_client.submit(concat_files, paths=ordered_files).result()
    else:
        concat_files(paths=ordered_files, progress=True)

    spec = segy_factory.spec
    return spec.text_header.itemsize + spec.binary_header.itemsize + live_traces * spec.trace.itemsize
