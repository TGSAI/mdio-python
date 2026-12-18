"""Serializer that formats the populated xarray dataset and writes it to MDIO / Zarr."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from mdio.api.io import to_mdio
from mdio.builder.xarray_builder import to_xarray_dataset
from mdio.constants import SEGY_INGEST_INCOMPLETE
from mdio.ingestion.segy.coordinates import populate_coordinates
from mdio.ingestion.segy.file_headers import add_segy_file_headers

if TYPE_CHECKING:
    from mdio.api.io import MDIOStore
    from mdio.builder.schemas.v1.dataset import Dataset
    from mdio.core.grid import Grid
    from mdio.ingestion.schema import ResolvedSchema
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


def stage_mdio(
    mdio_ds: Dataset,
    grid: Grid,
    non_dim_coords: dict[str, np.ndarray],
    file_info: SegyFileInfo,
    output_path: MDIOStore,
) -> None:
    """Stage the MDIO arrays, coordinates, file headers and mask before bulk trace ingestion.

    Args:
        mdio_ds: The constructed Dataset schema model.
        grid: The built ingestion grid.
        non_dim_coords: Non-dimension coordinate arrays extracted from trace headers.
        file_info: Metadata info of the SEG-Y file.
        output_path: Output path or native Zarr store for writing.
    """
    # 1. Convert to xarray dataset
    xr_dataset = to_xarray_dataset(mdio_ds=mdio_ds)

    # 2. Populate coordinates with grid mappings
    xr_dataset, drop_vars_delayed = populate_coordinates(
        dataset=xr_dataset,
        grid=grid,
        coords=non_dim_coords.copy(),  # Coordinate scattering consumes the mapping, not the arrays.
        spatial_coordinate_scalar=file_info.coordinate_scalar,
    )

    # 3. Attach SEG-Y text and binary file headers
    xr_dataset = add_segy_file_headers(xr_dataset, file_info)

    # 4. Populate trace mask
    xr_dataset.trace_mask.data[:] = grid.live_mask

    # 5. Initialize Zarr store with metadata (staged empty arrays)
    # The live mask precedes the trace writes. Only the driver can clear this after all workers succeed.
    xr_dataset.attrs[SEGY_INGEST_INCOMPLETE] = True
    to_mdio(xr_dataset, output_path=output_path, mode="w", compute=False)

    # 6. Write delayed coordinate variables and trace mask
    unindexed_dims = [d for d in xr_dataset.dims if d not in xr_dataset.coords]
    for d in unindexed_dims:
        if d in drop_vars_delayed:
            drop_vars_delayed.remove(d)

    meta_ds = xr_dataset[drop_vars_delayed + ["trace_mask"]]
    to_mdio(meta_ds, output_path=output_path, mode="r+", compute=True)
