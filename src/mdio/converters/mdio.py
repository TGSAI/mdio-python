"""Conversion from to MDIO various other formats."""

from __future__ import annotations

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from tqdm.dask import TqdmCallback

from mdio.api.io import _normalize_path
from mdio.api.io import open_mdio
from mdio.core.config import MDIOSettings
from mdio.segy._obstore import validate_obstore_client
from mdio.segy._shard_exporter import try_export_sharded_to_segy
from mdio.segy.blocked_io import to_segy
from mdio.segy.creation import concat_files
from mdio.segy.creation import mdio_spec_to_segy
from mdio.segy.creation import validate_local_output_path
from mdio.segy.utilities import project_headers_to_segy_spec
from mdio.segy.utilities import segy_export_rechunker

try:
    import distributed
except ImportError:
    distributed = None

if TYPE_CHECKING:
    from typing import Literal

    from segy.schema import SegySpec
    from upath import UPath

logger = logging.getLogger(__name__)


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

    Input MDIO can be local or cloud based. However, the output SEG-Y will be generated locally.

    A `selection_mask` can be provided (same shape as spatial grid) to export a subset.

    Args:
        segy_spec: The SEG-Y specification to use for the conversion.
        input_path: Store or URL (and cloud options) for MDIO file.
        output_path: Local SEG-Y file, replaced only after the export succeeds.
        selection_mask: Boolean array selecting traces. A shape mismatch or a selection
            with no live traces raises ``ValueError``.
        client: Execution/storage client. ``None`` (default) uses the fsspec backend with Dask's
            local threaded scheduler. Pass ``"obstore"`` to opt into the experimental direct
            streaming ``obstore`` exporter for sharded Zarr v3 stores (warns and falls back to
            fsspec/Dask when ineligible, e.g. unsharded stores). Pass a Dask
            ``distributed.Client`` to export across a distributed cluster. Unsupported
            string identifiers raise ``ValueError``.

    Raises:
        ImportError: if distributed package isn't installed when a distributed client is provided,
            or if ``obstore`` isn't installed when ``client="obstore"``.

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
    input_path = _normalize_path(input_path)
    output_path = _normalize_path(output_path)
    local_output_path = validate_local_output_path(output_path)

    dask_client: distributed.Client | None = None
    if isinstance(client, str):
        validate_obstore_client(client)
        if local_output_path is None:
            logger.warning(
                "Direct 'obstore' SEG-Y export currently targets local output paths (got protocol %r); "
                "falling back to standard fsspec/Dask export.",
                output_path.protocol,
            )
        elif try_export_sharded_to_segy(
            segy_spec=segy_spec,
            input_path=input_path,
            output_path=local_output_path,
            selection_mask=selection_mask,
        ):
            return
    elif client is not None:
        if distributed is None:
            msg = "Distributed client was provided, but `distributed` is not installed"
            raise ImportError(msg)
        dask_client = client

    # Stage local output alongside the trace parts so a failed export leaves the destination intact.
    temp_parent = local_output_path.parent if local_output_path is not None else None
    with TemporaryDirectory(dir=temp_parent) as tmp_dir:
        staged_path = Path(tmp_dir) / "export.sgy"
        target = _normalize_path(staged_path) if local_output_path is not None else output_path
        _export_with_dask(segy_spec, input_path, target, selection_mask, dask_client, tmp_dir)
        if local_output_path is not None:
            staged_path.replace(local_output_path)


def _export_with_dask(  # noqa: PLR0913
    segy_spec: SegySpec,
    input_path: UPath,
    output_path: UPath,
    selection_mask: np.ndarray | None,
    dask_client: distributed.Client | None,
    tmp_dir: str,
) -> None:
    """Write the SEG-Y headers and merge the selected trace blocks into the same file."""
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

    creation_args = [segy_spec, input_path, output_path, new_chunks]

    if dask_client is not None:
        dataset, segy_factory = dask_client.submit(mdio_spec_to_segy, *creation_args).result()
    else:
        dataset, segy_factory = mdio_spec_to_segy(*creation_args)

    trace_mask = dataset["trace_mask"].compute()

    if selection_mask is not None:
        if trace_mask.shape != selection_mask.shape:
            msg = "Selection mask and trace mask shapes do not match."
            raise ValueError(msg)
        selection_mask = trace_mask.copy(data=selection_mask)  # make into DataArray
        trace_mask = trace_mask & selection_mask

    # This handles the case if we are skipping a whole block.
    if trace_mask.sum() == 0:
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

    # Lazily pull the data with limits now.
    # All the variables, metadata, etc. is all sliced to the same range.
    dataset = dataset.isel(dim_slices)

    if selection_mask is not None:
        selection_mask = selection_mask[dim_slices]
        dataset["trace_mask"] = dataset["trace_mask"] & selection_mask

    projected_headers = project_headers_to_segy_spec(dataset["headers"].data, segy_spec)

    with TqdmCallback(desc="Unwrapping MDIO Blocks"):
        block_records = to_segy(
            samples=dataset[default_variable_name].data,
            headers=projected_headers,
            live_mask=dataset["trace_mask"].data,
            segy_factory=segy_factory,
            file_root=tmp_dir,
        )

        if dask_client is not None:
            block_records = block_records.compute()
        else:
            block_records = block_records.compute(num_workers=settings.export_cpus)

    ordered_files = [rec.path for rec in block_records.ravel() if rec != 0]
    ordered_files = [output_path] + ordered_files

    if dask_client is not None:
        _ = dask_client.submit(concat_files, paths=ordered_files).result()
    else:
        concat_files(paths=ordered_files, progress=True)
