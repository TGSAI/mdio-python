"""Serializer that formats the populated xarray dataset and writes it to MDIO / Zarr."""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING

import numpy as np

from mdio.api.io import to_mdio
from mdio.builder.xarray_builder import to_xarray_dataset
from mdio.ingestion.segy.coordinates import populate_coordinates
from mdio.ingestion.segy.file_headers import add_segy_file_headers
from mdio.segy import blocked_io

if TYPE_CHECKING:
    from typing import Literal

    from upath import UPath

    from mdio.builder.schemas import Dataset
    from mdio.core.grid import Grid
    from mdio.ingestion.schema import ResolvedSchema
    from mdio.segy.file import SegyFileArguments
    from mdio.segy.file import SegyFileInfo

logger = logging.getLogger(__name__)


def extract_non_dim_coords(schema: ResolvedSchema, indexed_headers: np.ndarray) -> dict[str, np.ndarray]:
    """Extract non-dimension coordinate columns from transformed trace headers.

    Args:
        schema: Resolved schema specifying expected coordinates.
        indexed_headers: Structured array of transformed trace headers.

    Returns:
        Mapping from coordinate name to 1-D NumPy array of trace values.
    """
    non_dim_coords: dict[str, np.ndarray] = {}
    field_names = indexed_headers.dtype.names or ()
    for coord in schema.coordinates:
        if coord.name in field_names:
            non_dim_coords[coord.name] = np.array(indexed_headers[coord.name])
        else:
            logger.warning(
                "Coordinate '%s' expected by schema but not found in transformed headers.",
                coord.name,
            )
    return non_dim_coords


def serialize_to_mdio(  # noqa: PLR0913
    mdio_ds: Dataset,
    grid: Grid,
    non_dim_coords: dict[str, np.ndarray],
    schema: ResolvedSchema,
    file_info: SegyFileInfo,
    segy_file_kwargs: SegyFileArguments,
    output_path: UPath,
    client: Literal["obstore"] | None = None,
) -> None:
    """Serialize the constructed MDIO Dataset and populate it with trace data.

    This function coordinates coordinate population, trace mask writing, file headers,
    staged to_mdio Zarr writes, and the final blocked-I/O writing.

    Args:
        mdio_ds: The constructed Dataset schema model.
        grid: The built ingestion Grid. Note: ``grid.live_mask`` is cleared to ``None`` once
            written to the Zarr store so host RAM is freed before spawning worker processes.
        non_dim_coords: Non-dimension coordinate arrays extracted from trace headers. Note: the
            mapping is cleared in place after coordinates are scattered onto the dataset.
        schema: Resolved schema of the dataset.
        file_info: Metadata info of the SEG-Y file.
        segy_file_kwargs: SEG-Y file arguments.
        output_path: Universal output path for writing.
        client: Storage backend client (``None`` for fsspec/Zarr, ``"obstore"`` for experimental
            streaming sharded writes).
    """
    # 1. Convert to xarray dataset
    xr_dataset = to_xarray_dataset(mdio_ds=mdio_ds)

    # 2. Populate coordinates with grid mappings
    xr_dataset, drop_vars_delayed = populate_coordinates(
        dataset=xr_dataset,
        grid=grid,
        coords=non_dim_coords,
        spatial_coordinate_scalar=file_info.coordinate_scalar,
    )
    # Coordinate arrays have been scattered onto xr_dataset; free the 1-D trace copies now.
    non_dim_coords.clear()

    # 3. Attach SEG-Y text and binary file headers
    xr_dataset = add_segy_file_headers(xr_dataset, file_info)

    # 4. Populate trace mask
    xr_dataset.trace_mask.data[:] = grid.live_mask

    # 5. Initialize Zarr store with metadata (staged empty arrays)
    to_mdio(xr_dataset, output_path=output_path, mode="w", compute=False)

    # 6. Write delayed coordinate variables and trace mask
    unindexed_dims = [d for d in xr_dataset.dims if d not in xr_dataset.coords]
    for d in unindexed_dims:
        if d in drop_vars_delayed:
            drop_vars_delayed.remove(d)

    meta_ds = xr_dataset[drop_vars_delayed + ["trace_mask"]]
    to_mdio(meta_ds, output_path=output_path, mode="r+", compute=True)

    # Drop written coordinate/mask arrays and release host RAM before spawning blocked-I/O workers.
    xr_dataset = xr_dataset.drop_vars([*drop_vars_delayed, "trace_mask"], errors="ignore")
    del meta_ds
    grid.live_mask = None
    gc.collect()

    # 7. Write bulk trace data and structured headers via blocked-I/O workers
    blocked_io.to_zarr(
        segy_file_kwargs=segy_file_kwargs,
        output_path=output_path,
        grid_map=grid.map,
        dataset=xr_dataset,
        data_variable_name=schema.default_variable_name,
        client=client,
    )
