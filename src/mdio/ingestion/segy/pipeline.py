"""Ingestion pipeline for SEG-Y to MDIO."""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING

import numpy as np
from segy.config import SegyFileSettings

from mdio.api.io import _normalize_path
from mdio.builder.xarray_builder import validate_zarr_v3_for_sharding
from mdio.converters.exceptions import GridTraceCountError
from mdio.core.grid import Grid
from mdio.ingestion.dataset_factory import build_mdio_dataset
from mdio.ingestion.grid_qc import grid_density_qc
from mdio.ingestion.metadata import add_grid_override_to_metadata
from mdio.ingestion.schema.resolver import SchemaResolver
from mdio.ingestion.segy.coordinates import get_spatial_coordinate_unit
from mdio.ingestion.segy.coordinates import resolve_units
from mdio.ingestion.segy.index_strategies import IndexStrategyRegistry
from mdio.ingestion.segy.raw_headers import build_raw_header_variables
from mdio.ingestion.segy.reader import read_index_headers
from mdio.ingestion.segy.serializer import extract_non_dim_coords
from mdio.ingestion.segy.serializer import stage_mdio
from mdio.ingestion.segy.validation import validate_spec_in_template
from mdio.segy import blocked_io
from mdio.segy._obstore import resolve_obstore_client
from mdio.segy._obstore import resolve_segy_obstore_input
from mdio.segy._obstore import warn_unsharded_obstore_fallback
from mdio.segy._obstore_options import UnsupportedObstoreConfigError
from mdio.segy.file import get_segy_file_info
from mdio.segy.geometry import validate_overrides_for_template
from mdio.segy.utilities import build_mdio_header_type

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from segy.config import SegyHeaderOverrides
    from segy.schema import SegySpec
    from upath import UPath

    from mdio.builder.templates.base import AbstractDatasetTemplate
    from mdio.core.dimension import Dimension
    from mdio.ingestion.schema import ResolvedSchema
    from mdio.segy.file import SegyFileArguments
    from mdio.segy.geometry import GridOverrides

logger = logging.getLogger(__name__)


def _resolve_output_path(output_path: UPath | Path | str, overwrite: bool) -> UPath:
    """Normalize output path and verify overwrite policy.

    Args:
        output_path: Output location path.
        overwrite: Whether to allow overwriting an existing directory.

    Returns:
        Normalized output path.

    Raises:
        FileExistsError: If output path exists and overwrite is False.
    """
    output_path = _normalize_path(output_path)
    if not overwrite and output_path.exists():
        err = f"Output location '{output_path.as_posix()}' exists. Set `overwrite=True` if intended."
        raise FileExistsError(err)
    return output_path


def _verify_calculated_dimensions(
    schema: ResolvedSchema,
    dimensions: list[Dimension],
    template_name: str,
) -> None:
    """Verify all calculated dimensions required by the schema were produced.

    Args:
        schema: Resolved dataset schema.
        dimensions: Dimensions produced during header analysis.
        template_name: Name of the dataset template.

    Raises:
        ValueError: If a required calculated dimension is missing.
    """
    missing = schema.missing_calculated_dimensions(dim.name for dim in dimensions)
    if missing:
        err = (
            f"Required computed fields {sorted(missing)} for template {template_name} not found "
            f"after grid overrides. Please ensure the correct grid overrides are applied."
        )
        raise ValueError(err)


def _build_grid(dimensions: list[Dimension], indexed_headers: np.ndarray, num_traces: int) -> Grid:
    """Build the ingestion grid, run density QC, and verify live trace count.

    Args:
        dimensions: Ordered dimensions.
        indexed_headers: Transformed trace headers.
        num_traces: Expected trace count.

    Returns:
        Built and validated ingestion grid.

    Raises:
        RuntimeError: If grid construction did not produce a live mask.
        GridTraceCountError: If live trace count does not match expected trace count.
    """
    grid = Grid(dims=dimensions)
    grid_density_qc(grid, num_traces)
    grid.build_map(indexed_headers)

    mask = grid.live_mask
    if mask is None:
        msg = "Missing live mask after SEG-Y grid construction."
        raise RuntimeError(msg)
    live_trace_count = sum(int(np.count_nonzero(mask.blocks[idx])) for idx in np.ndindex(*mask.cdata_shape))
    if live_trace_count != num_traces:
        for dim_name in grid.dim_names:
            logger.warning("%s min: %s max: %s", dim_name, grid.get_min(dim_name), grid.get_max(dim_name))
        logger.warning("Ingestion grid shape: %s.", grid.shape)
        raise GridTraceCountError(live_trace_count, num_traces)

    return grid


def _validate_ingest_schema(
    schema: ResolvedSchema,
    *,
    use_obstore: bool,
) -> bool:
    """Fail fast on schema/store mismatches before scanning SEG-Y headers."""
    if schema.shard_shape is not None:
        validate_zarr_v3_for_sharding(schema.default_variable_name)
    elif use_obstore:
        warn_unsharded_obstore_fallback("ingestion", "fsspec/Zarr writes")
        return False
    return use_obstore


def _resolve_segy_input_settings(input_path: UPath, *, use_obstore: bool) -> tuple[str, SegyFileSettings]:
    """Resolve SEG-Y input URL and explicit backend settings once for ingestion."""
    fsspec_settings = SegyFileSettings(
        storage_backend="fsspec",
        storage_options=dict(input_path.storage_options),
    )
    fallback = (input_path.as_posix(), fsspec_settings)
    if not use_obstore:
        return fallback
    try:
        url, options = resolve_segy_obstore_input(input_path, storage_options=fsspec_settings.storage_options)
    except UnsupportedObstoreConfigError as exc:
        logger.warning("Could not initialize obstore SEG-Y reader (%s); falling back to fsspec.", exc)
        return fallback
    return url, fsspec_settings.model_copy(update={"storage_backend": "obstore", "storage_options": options})


def segy_to_mdio(  # noqa: PLR0913
    segy_spec: SegySpec,
    mdio_template: AbstractDatasetTemplate,
    input_path: UPath | Path | str,
    output_path: UPath | Path | str,
    overwrite: bool = False,
    grid_overrides: GridOverrides | None = None,
    segy_header_overrides: SegyHeaderOverrides | None = None,
    client: Literal["obstore"] | None = None,
) -> None:
    """Convert SEG-Y file to MDIO dataset.

    Args:
        segy_spec: SEG-Y file specification.
        mdio_template: MDIO dataset template.
        input_path: Input SEG-Y file path.
        output_path: Output MDIO dataset path.
        overwrite: Whether to overwrite existing output.
        grid_overrides: Grid override configuration.
        segy_header_overrides: Specific header overrides.
        client: ``None`` uses fsspec/Zarr. For sharded Zarr v3 stores, ``"obstore"`` enables
            experimental direct SEG-Y range reads and streaming shard writes. Ineligible
            inputs or outputs fall back to the standard backend with a warning.

    Raises:  # noqa: DOC502
        RuntimeError: If grid construction did not produce a trace map or mask.
        FileExistsError: If output path exists and overwrite is False.
        ImportError: If ``client="obstore"`` is requested without ``obstore`` installed.
        ValueError: If ``client`` is unsupported, required fields are missing, or required
            calculated dimensions are missing.
        GridTraceCountError: If built grid live trace count does not match SEG-Y file trace count.
    """
    use_obstore = resolve_obstore_client(client)

    validate_overrides_for_template(grid_overrides, mdio_template)
    validate_spec_in_template(segy_spec, mdio_template)

    # Grid overrides are SEG-Y specific: the registry maps them to a schema reshape that the
    # format-agnostic resolver then applies. Resolve before file I/O so invalid shard/format
    # configurations fail fast before scanning SEG-Y headers.
    schema_effect = IndexStrategyRegistry().schema_effect(grid_overrides)
    schema = SchemaResolver().resolve(mdio_template, schema_effect)
    use_obstore = _validate_ingest_schema(schema, use_obstore=use_obstore)

    input_path = _normalize_path(input_path)
    output_path = _resolve_output_path(output_path, overwrite)

    segy_url, segy_settings = _resolve_segy_input_settings(input_path, use_obstore=use_obstore)
    segy_file_kwargs: SegyFileArguments = {
        "url": segy_url,
        "spec": segy_spec,
        "settings": segy_settings,
        "header_overrides": segy_header_overrides,
    }
    segy_file_info = get_segy_file_info(segy_file_kwargs)

    spatial_unit = get_spatial_coordinate_unit(segy_file_info)
    units = resolve_units(mdio_template, spatial_unit)

    indexed_headers, dimensions = read_index_headers(
        segy_file_kwargs=segy_file_kwargs,
        file_info=segy_file_info,
        schema=schema,
        grid_overrides=grid_overrides,
        synthesize_dims=mdio_template.synthesize_missing_dims,
        template=mdio_template,
    )
    _verify_calculated_dimensions(schema, dimensions, mdio_template.name)

    grid = _build_grid(dimensions, indexed_headers, segy_file_info.num_traces)
    non_dim_coords = extract_non_dim_coords(schema, indexed_headers)
    # Release the full header table before staging/writing so worker pools have full host RAM.
    del indexed_headers

    header_dtype = build_mdio_header_type(segy_spec)
    extra_variables = build_raw_header_variables(schema, sizes=grid.shape)
    mdio_ds = build_mdio_dataset(
        schema=schema,
        sizes=grid.shape,
        header_dtype=header_dtype,
        units=units,
        extra_variables=extra_variables,
    )
    add_grid_override_to_metadata(dataset=mdio_ds, grid_overrides=grid_overrides)

    stage_mdio(
        mdio_ds=mdio_ds,
        grid=grid,
        non_dim_coords=non_dim_coords,
        file_info=segy_file_info,
        output_path=output_path,
    )
    # Only the compressed trace map needs to survive into the bulk transfer.
    grid_map = grid.trace_map
    del grid, non_dim_coords, mdio_ds
    gc.collect()
    blocked_io.to_zarr(
        segy_file_kwargs=segy_file_kwargs,
        output_path=output_path,
        grid_map=grid_map,
        data_variable_name=schema.default_variable_name,
        direct_shard_writes=use_obstore,
    )
