"""This module defines `LabeledArray`, `Coordinate`, and `Variable`.

`LabeledArray` is a basic array unit which includes basic properties like
name, dimension, data type, compressor etc.

`Coordinate` extends the `LabeledArray` class, it represents the Coordinate
array in the MDIO format. It has dimensions which are fully defined and can hold
additional metadata.

`Variable` is another class that extends the `LabeledArray`. It represents a
variable in MDIO format. It can have coordinates and can also hold metadata.

`HeaderVariable` is a standalone metadata-only variable whose content lives
entirely in its attributes (e.g. SEG-Y file/trace headers). It does not extend
`LabeledArray` on purpose: header variables carry no compressor, no
coordinates, and no structured data types.
"""

from typing import Any
from typing import Literal

from pydantic import Field
from pydantic import SerializerFunctionWrapHandler
from pydantic import model_serializer

from mdio.builder.schemas.base import NamedArray
from mdio.builder.schemas.chunk_grid import RectilinearChunkGrid
from mdio.builder.schemas.chunk_grid import RegularChunkGrid
from mdio.builder.schemas.core import CamelCaseStrictModel
from mdio.builder.schemas.dtype import FixedStringType
from mdio.builder.schemas.dtype import ScalarType
from mdio.builder.schemas.v1.stats import SummaryStatistics
from mdio.builder.schemas.v1.units import AllUnitModel


class CoordinateMetadata(CamelCaseStrictModel):
    """Reduced Metadata, perfect for simple Coordinates."""

    units_v1: AllUnitModel | None = Field(default=None)
    attributes: dict[str, Any] | None = Field(default=None)


class VariableMetadata(CoordinateMetadata):
    """Complete Metadata for Variables and complex or large Coordinates."""

    chunk_grid: RegularChunkGrid | RectilinearChunkGrid | None = Field(
        default=None,
        description="Chunk grid specification for the array.",
    )

    stats_v1: SummaryStatistics | list[SummaryStatistics] | None = Field(
        default=None,
        description="Minimal summary statistics.",
    )


class Coordinate(NamedArray):
    """A simple MDIO Coordinate array with metadata.

    For large or complex Coordinates, define a Variable instead.
    """

    data_type: ScalarType = Field(..., description="Data type of Coordinate.")
    metadata: CoordinateMetadata | None = Field(default=None, description="Coordinate Metadata.")


class Variable(NamedArray):
    """An MDIO Variable that has coordinates and metadata."""

    coordinates: list[Coordinate] | list[str] | None = Field(
        default=None,
        description="Coordinates of the MDIO Variable dimensions.",
    )
    metadata: VariableMetadata | None = Field(default=None, description="Variable Metadata.")


class HeaderVariableMetadata(CamelCaseStrictModel):
    """Metadata for header variables."""

    attributes: dict[str, Any] | None = Field(default=None, description="User attributes as key/value pairs.")

    @model_serializer(mode="wrap")
    def _serialize_without_null_sentinels(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Omit optional keys instead of emitting null sentinels.

        The strict C++ creation-JSON schema accepts only a real object for
        this model, so an absent value must serialize as a missing key, never
        as ``null``.
        """
        dump = handler(self)
        if self.attributes is None:
            dump.pop("attributes", None)
        return dump


class HeaderVariable(CamelCaseStrictModel):
    """A metadata-only variable whose content lives in attributes."""

    name: str = Field(..., description="Name of the header variable.")
    long_name: str | None = Field(default=None, description="Fully descriptive name.")
    data_type: Literal[ScalarType.BYTES240] | FixedStringType = Field(
        ..., description="Type of the header (string/bytes families)."
    )
    dimensions: list[str] = Field(..., description="Dimension labels; empty for a scalar header.")
    metadata: HeaderVariableMetadata | None = Field(default=None, description="Header variable metadata.")

    @model_serializer(mode="wrap")
    def _serialize_without_null_sentinels(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Omit optional keys instead of emitting null sentinels.

        The strict C++ creation-JSON schema has no null branches for the
        ``longName`` and ``metadata`` properties, so unset values must
        serialize as missing keys, never as ``null``. Required fields
        (``name``, ``dataType``, ``dimensions``) always serialize.
        """
        dump = handler(self)
        if self.long_name is None:
            dump.pop("longName", None)
        if self.metadata is None:
            dump.pop("metadata", None)
        return dump
