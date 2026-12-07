"""SEG-Y grid-override schema reshapes.

These :class:`~mdio.ingestion.schema.models.SchemaEffect` implementations reshape a
:class:`~mdio.ingestion.schema.models.ResolvedSchema` for trace-producing grid overrides.
They live in the SEG-Y package because their vocabulary (``trace``, ``NonBinned``,
``HasDuplicates``) is SEG-Y specific; the
:class:`~mdio.ingestion.segy.index_strategies.IndexStrategyRegistry` selects the right one.
"""

from __future__ import annotations

from mdio.builder.schemas.dtype import ScalarType
from mdio.builder.templates.types import CoordinateSpec
from mdio.ingestion.schema.models import DimensionSpec
from mdio.ingestion.schema.models import ResolvedSchema
from mdio.ingestion.schema.models import SchemaEffect

_TRACE_DIM = "trace"


def _reshape_axes(
    schema: ResolvedSchema,
    *,
    drop_names: set[str],
    trace_size: int | None,
) -> tuple[list[DimensionSpec], tuple[int, ...], tuple[int, ...] | None]:
    """Compute reshaped dimensions, chunk_shape, and optional shard_shape in one pass.

    When ``trace_size`` is provided, inserts a calculated ``trace`` spatial dimension with that
    chunk (and, if sharded, shard) extent before the non-spatial dimensions.
    """
    kept_spatial = [i for i, d in enumerate(schema.dimensions) if d.is_spatial and d.name not in drop_names]
    non_spatial = [i for i, d in enumerate(schema.dimensions) if not d.is_spatial]

    def _project(values: tuple[int, ...]) -> tuple[int, ...]:
        head = [values[i] for i in kept_spatial]
        tail = [values[i] for i in non_spatial]
        return (*head, trace_size, *tail) if trace_size is not None else (*head, *tail)

    inserted = [DimensionSpec(name=_TRACE_DIM, is_spatial=True, is_calculated=True)] if trace_size is not None else []
    dimensions = [schema.dimensions[i] for i in kept_spatial] + inserted + [schema.dimensions[i] for i in non_spatial]
    chunk_shape = _project(schema.chunk_shape)
    shard_shape = _project(schema.shard_shape) if schema.shard_shape is not None else None
    return dimensions, chunk_shape, shard_shape


class InsertTraceDimEffect(SchemaEffect):
    """Insert a calculated trace dimension before the vertical axis.

    Args:
        chunksize: Chunk size for the trace dimension (also used as its shard extent when sharded).
    """

    def __init__(self, chunksize: int = 1) -> None:
        self.chunksize = chunksize

    def apply(self, schema: ResolvedSchema) -> ResolvedSchema:
        """Insert the trace dimension and its chunk before the vertical dimension."""
        new_dimensions, new_chunk_shape, new_shard_shape = _reshape_axes(
            schema,
            drop_names=set(),
            trace_size=self.chunksize,
        )
        return ResolvedSchema.model_validate(
            schema.model_copy(
                update={
                    "dimensions": new_dimensions,
                    "chunk_shape": new_chunk_shape,
                    "shard_shape": new_shard_shape,
                }
            ).model_dump()
        )


class CollapseToTraceEffect(SchemaEffect):
    """Collapse spatial dimensions into a single trace dimension.

    Args:
        chunksize: Chunk size for the trace dimension (also used as its shard extent when sharded).
        collapse_dims: Names of spatial dimensions to collapse. If None, collapses
            all spatial dimensions except the first.
    """

    def __init__(self, chunksize: int | None, collapse_dims: tuple[str, ...] | None = None) -> None:
        self.chunksize = chunksize
        self.collapse_dims = collapse_dims

    def _resolve_collapse_dims(self, schema: ResolvedSchema) -> tuple[str, ...]:
        """Resolve the spatial dimensions to collapse."""
        if self.collapse_dims is not None:
            return self.collapse_dims
        spatial = schema.spatial_dimensions()
        return tuple(dim.name for dim in spatial[1:]) if len(spatial) > 1 else ()

    def apply(self, schema: ResolvedSchema) -> ResolvedSchema:
        """Collapse spatial dimensions into trace and rewrite coordinates."""
        collapse = self._resolve_collapse_dims(schema)
        collapse_set = set(collapse)
        replaced_count = sum(1 for dim in schema.dimensions if dim.name in collapse_set)

        if replaced_count > 0 and self.chunksize is None:
            msg = "chunksize must be provided when collapsing spatial dimensions into 'trace'."
            raise ValueError(msg)

        new_dimensions, new_chunk_shape, new_shard_shape = _reshape_axes(
            schema,
            drop_names=collapse_set,
            trace_size=self.chunksize if replaced_count > 0 else None,
        )
        new_coordinates = self._rewrite_coordinates(schema, collapse, collapse_set, replaced_count)

        return ResolvedSchema.model_validate(
            schema.model_copy(
                update={
                    "dimensions": new_dimensions,
                    "coordinates": new_coordinates,
                    "chunk_shape": new_chunk_shape,
                    "shard_shape": new_shard_shape,
                }
            ).model_dump()
        )

    @staticmethod
    def _rewrite_coordinates(
        schema: ResolvedSchema,
        collapse: tuple[str, ...],
        collapse_set: set[str],
        replaced_count: int,
    ) -> list[CoordinateSpec]:
        """Rewrite coordinate dimensions and add collapsed dimensions as trace coordinates."""
        rewritten: list[CoordinateSpec] = []
        for coord in schema.coordinates:
            had_collapsed = any(name in collapse_set for name in coord.dimensions)
            dims = tuple(name for name in coord.dimensions if name not in collapse_set)
            if had_collapsed and replaced_count > 0:
                dims = (*dims, _TRACE_DIM)
            rewritten.append(coord.model_copy(update={"dimensions": dims}))

        existing = {coord.name for coord in rewritten}
        dtype_by_dim = {dim.name: dim.dtype for dim in schema.dimensions}
        for name in collapse:
            if name in existing:
                continue
            rewritten.append(
                CoordinateSpec(
                    name=name,
                    dimensions=(_TRACE_DIM,),
                    dtype=dtype_by_dim.get(name, ScalarType.INT32),
                )
            )
        return rewritten
