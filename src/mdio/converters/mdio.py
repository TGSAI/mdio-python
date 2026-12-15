"""Conversion from to MDIO various other formats."""

from __future__ import annotations

from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
from tqdm.dask import TqdmCallback

from mdio.api.io import _normalize_path
from mdio.api.io import open_mdio
from mdio.core.config import MDIOSettings
from mdio.segy._obstore import resolve_obstore_client
from mdio.segy._shard_exporter import try_export_sharded_to_segy
from mdio.segy.blocked_io import to_segy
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
    from typing import Any
    from typing import Literal

    from numpy.typing import NDArray
    from segy.schema import SegySpec
    from upath import UPath
    from zarr import Array as zarr_Array


def _resolve_export_client(client: object) -> tuple[bool, distributed.Client | None]:
    """Resolve and validate ``client`` into ``(use_obstore, dask_client)``."""
    if distributed is not None and isinstance(client, distributed.Client):
        return False, client
    return resolve_obstore_client(client), None


def _normalize_selection_mask(
    mask: np.ndarray | da.Array | zarr_Array[Any] | None,
) -> NDArray[np.bool_] | da.Array | zarr_Array[Any] | None:
    """Validate mask dtype; normalize NumPy and Dask masks lazily while keeping Zarr arrays native."""
    if mask is None:
        return None
    if mask.dtype.kind not in "biu":
        msg = f"Selection mask must have boolean or integer dtype, got {mask.dtype}."
        raise ValueError(msg)
    if isinstance(mask, np.ndarray):
        return np.asarray(mask, dtype=bool)
    if isinstance(mask, da.Array):
        if mask.dtype == np.bool_:
            return mask
        normalized: da.Array = mask.astype(bool)  # type: ignore[no-untyped-call]
        return normalized
    return mask


def mdio_to_segy(
    segy_spec: SegySpec,
    input_path: UPath | Path | str,
    output_path: UPath | Path | str,
    selection_mask: np.ndarray | da.Array | zarr_Array[Any] | None = None,
    client: distributed.Client | Literal["obstore"] | None = None,
) -> None:
    """Convert MDIO file to SEG-Y format.

    We export N-D seismic data to the flattened SEG-Y format used in data transmission.

    The input headers are preserved as is, and will be transferred to the output file.

    Input MDIO can be local or cloud based. However, the output SEG-Y will be generated locally.

    A `selection_mask` can be provided (same shape as spatial grid) to export a subset.

    Args:
        segy_spec: The SEG-Y specification to use for the conversion.
        input_path: Store or URL (and cloud options) for MDIO file.
        output_path: Local SEG-Y file, replaced only after the export succeeds.
        selection_mask: Boolean or integer array selecting traces. Nonzero values select
            live traces. A shape mismatch or a selection with no live traces raises ``ValueError``.
        client: Execution/storage client. ``None`` (default) uses the fsspec backend with Dask's
            local threaded scheduler. Pass ``"obstore"`` to opt into the experimental direct
            streaming ``obstore`` exporter for sharded Zarr v3 stores (warns and falls back to
            fsspec/Dask when ineligible, e.g. unsharded stores). Pass a Dask
            ``distributed.Client`` to export across a distributed cluster. The driver and
            all workers must share the output directory at the same absolute path.
            Unsupported string identifiers raise ``ValueError``.

    Raises:  # noqa: DOC502
        ImportError: if ``obstore`` isn't installed when ``client="obstore"``.
        RuntimeError: if the staged local file does not have the expected byte count.
        ValueError: if the output is non-local, the client is unsupported, or the mask is invalid.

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
    local_output_path = validate_local_output_path(_normalize_path(output_path))
    input_path = _normalize_path(input_path)
    use_obstore, dask_client = _resolve_export_client(client)

    mask = _normalize_selection_mask(selection_mask)

    with staged_local_segy_path(local_output_path) as staged_path:
        expected_bytes = None
        if use_obstore:
            expected_bytes = try_export_sharded_to_segy(
                segy_spec=segy_spec,
                input_path=input_path,
                output_path=staged_path,
                selection_mask=mask,
            )
        if expected_bytes is None:
            with TemporaryDirectory(dir=staged_path.parent) as tmp_dir:
                expected_bytes = _export_with_dask(
                    segy_spec, input_path, _normalize_path(staged_path), mask, dask_client, tmp_dir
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
    input_path: UPath,
    output_path: UPath,
    selection_mask: NDArray[np.bool_] | da.Array | zarr_Array[Any] | None,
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
        if isinstance(selection_mask, (np.ndarray, da.Array)):
            mask_for_dask: NDArray[np.bool_] | da.Array = selection_mask
        else:
            mask_for_dask = da.asarray(selection_mask, chunks=selection_mask.chunks, dtype=bool)  # type: ignore[no-untyped-call]
        trace_mask = trace_mask & mask_for_dask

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
