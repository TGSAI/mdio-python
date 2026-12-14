"""Immutable schema models that fully describe a dataset before any data is scanned."""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import Any

from pydantic import BaseModel
from pydantic import Field
from pydantic import model_validator

from mdio.builder.schemas.chunk_grid import validate_shape
from mdio.builder.schemas.chunk_grid import validate_shard_alignment
from mdio.builder.schemas.dtype import ScalarType
from mdio.builder.templates.types import CoordinateSpec  # noqa: TC001  (pydantic needs this at runtime)

if TYPE_CHECKING:
    from collections.abc import Iterable


class DimensionSpec(BaseModel):
    """Specification for a dataset dimension.

    Attributes:
        name: Name of the dimension.
        is_spatial: True if the dimension is spatial, False for the vertical/data-domain.
        is_calculated: True if coordinate values are produced by an index strategy.
        dtype: Coordinate data type.
    """

    name: str
    is_spatial: bool = True
    is_calculated: bool = False
    dtype: ScalarType = ScalarType.INT32


class ResolvedSchema(BaseModel):
    """Resolved schema for dataset ingestion.

    Attributes:
        name: Name of the dataset or template.
        dimensions: Specifications for the dimensions.
        coordinates: Specifications for the coordinates.
        chunk_shape: Chunk (read-unit) size for each dimension.
        shard_shape: Optional shard (storage-object/write-unit) size for each dimension. ``None``
            means no sharding. When set, must match ``dimensions`` rank and resolve to a whole
            multiple of ``chunk_shape`` per dimension.
        metadata: Metadata attributes.
        default_variable_name: Name of the primary data variable.
        crs: Optional coordinate reference system identifier, e.g. ``EPSG:32610``.
    """

    name: str
    dimensions: list[DimensionSpec]
    coordinates: list[CoordinateSpec]
    chunk_shape: tuple[int, ...]
    shard_shape: tuple[int, ...] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    default_variable_name: str = "amplitude"
    crs: str | None = None

    @model_validator(mode="after")
    def _validate_shapes(self) -> ResolvedSchema:
        """Fail fast on invalid chunk or shard shapes before scanning input data."""
        ndim = len(self.dimensions)
        validate_shape(self.chunk_shape, "chunk_shape", expected_ndim=ndim)
        if self.shard_shape is not None:
            validate_shape(self.shard_shape, "shard_shape", expected_ndim=ndim)
            validate_shard_alignment(self.chunk_shape, self.shard_shape)
        return self

    def required_fields(self) -> set[str]:
        """Get names of fields required from the source to materialize this schema."""
        fields = {dim.name for dim in self.dimensions if dim.is_spatial and not dim.is_calculated}
        fields.update(coord.name for coord in self.coordinates)
        return fields

    def spatial_dimensions(self) -> list[DimensionSpec]:
        """Get spatial dimensions."""
        return [dim for dim in self.dimensions if dim.is_spatial]

    def missing_calculated_dimensions(self, produced_names: Iterable[str]) -> list[str]:
        """Get calculated spatial dimensions absent from actual produced dimensions.

        Args:
            produced_names: Names of dimensions actually produced.

        Returns:
            List of missing calculated spatial dimension names.
        """
        produced = set(produced_names)
        return [
            dim.name for dim in self.dimensions if dim.is_spatial and dim.is_calculated and dim.name not in produced
        ]


class SchemaEffect(ABC):
    """A format-agnostic reshape applied to a :class:`ResolvedSchema`.

    Concrete effects and the logic that selects them live with the ingestion format that
    needs them (for SEG-Y grid overrides, see :mod:`mdio.ingestion.segy.schema_effects`).
    """

    @abstractmethod
    def apply(self, schema: ResolvedSchema) -> ResolvedSchema:
        """Return a new schema with this effect applied; ``schema`` is left unchanged."""
