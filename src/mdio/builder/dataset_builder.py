"""Builder pattern implementation for MDIO v1 schema models."""

from datetime import UTC
from datetime import datetime
from enum import Enum
from enum import auto
from importlib import metadata
from typing import Any
from typing import Literal

try:
    __version__ = metadata.version("multidimio")
except metadata.PackageNotFoundError:
    __version__ = "unknown"
from mdio.builder.formatting_html import dataset_builder_repr_html
from mdio.builder.schemas.compressors import ZFP
from mdio.builder.schemas.compressors import Blosc
from mdio.builder.schemas.dimension import NamedDimension
from mdio.builder.schemas.dtype import FixedStringType
from mdio.builder.schemas.dtype import ScalarType
from mdio.builder.schemas.dtype import StructuredType
from mdio.builder.schemas.v1.dataset import Dataset
from mdio.builder.schemas.v1.dataset import DatasetMetadata
from mdio.builder.schemas.v1.variable import Coordinate
from mdio.builder.schemas.v1.variable import CoordinateMetadata
from mdio.builder.schemas.v1.variable import HeaderVariable
from mdio.builder.schemas.v1.variable import HeaderVariableMetadata
from mdio.builder.schemas.v1.variable import Variable
from mdio.builder.schemas.v1.variable import VariableMetadata


class _BuilderState(Enum):
    """States for the template builder."""

    INITIAL = auto()
    HAS_DIMENSIONS = auto()
    HAS_COORDINATES = auto()
    HAS_VARIABLES = auto()


def _get_named_dimension(dimensions: list[NamedDimension], name: str, size: int | None = None) -> NamedDimension | None:
    """Get a dimension by name and optional size from the list[NamedDimension]."""
    if dimensions is None:
        return False
    if not isinstance(name, str):
        msg = f"Expected str, got {type(name).__name__}"
        raise TypeError(msg)

    nd = next((dim for dim in dimensions if dim.name == name), None)
    if nd is None:
        return None
    if size is not None and nd.size != size:
        msg = f"Dimension {name!r} found but size {nd.size} does not match expected size {size}"
        raise ValueError(msg)
    return nd


class MDIODatasetBuilder:
    """Builder for creating MDIO datasets with enforced build order.

    This builder implements the builder pattern to create MDIO datasets with a v1 schema.
    It enforces a specific build order to ensure valid dataset construction:
    1. Must add dimensions first via add_dimension()
    2. Can optionally add coordinates via add_coordinate()
    3. Must add variables via add_variable()
    4. Can optionally add metadata-only header variables via add_header_variable()
       (allowed at any point; scalar headers need no dimensions, shaped headers
       reference dimensions registered via add_dimension)
    5. Must call build() to create the dataset.
    """

    def __init__(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        crs: str | None = None,
    ):
        self._metadata = DatasetMetadata(
            name=name,
            api_version=__version__,
            created_on=datetime.now(UTC),
            attributes=attributes,
            crs=crs,
        )
        self._dimensions: list[NamedDimension] = []
        self._coordinates: list[Coordinate] = []
        self._variables: list[Variable] = []
        self._header_variables: list[HeaderVariable] = []
        self._state = _BuilderState.INITIAL
        self._unnamed_variable_counter = 0

    def add_dimension(self, name: str, size: int) -> "MDIODatasetBuilder":
        """Add a dimension.

        This function be called at least once before adding coordinates or variables.

        Args:
            name: Name of the dimension
            size: Size of the dimension

        Raises:
            ValueError: If 'name' is not a non-empty string.
                        If 'size' is not a positive integer.
                        If the dimension is already defined with a conflicting size.

        Returns:
            self: Returns self for method chaining
        """
        if not name:
            msg = "'name' must be a non-empty string"
            raise ValueError(msg)
        # bool is an int subclass in Python, but True/False are not valid sizes
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            msg = f"'size' must be a positive integer, got {size!r}"
            raise ValueError(msg)

        # Re-adding the same name with the same size merges as a no-op; a
        # different size for the same name is a conflicting declaration.
        old_dim = next((e for e in self._dimensions if e.name == name), None)
        if old_dim is not None:
            if old_dim.size != size:
                msg = (
                    f"Dimension {name!r} is already defined with size {old_dim.size}; "
                    f"conflicting size {size} is not allowed"
                )
                raise ValueError(msg)
            return self

        dim = NamedDimension(name=name, size=size)
        self._dimensions.append(dim)
        self._state = _BuilderState.HAS_DIMENSIONS
        return self

    def add_coordinate(  # noqa: PLR0913
        self,
        name: str,
        *,
        long_name: str = None,
        dimensions: tuple[str, ...],
        data_type: ScalarType,
        compressor: Blosc | ZFP | None = None,
        metadata: CoordinateMetadata | None = None,
    ) -> "MDIODatasetBuilder":
        """Add a coordinate after adding at least one dimension.

        This function must be called after all required dimensions are added via add_dimension().
        This call will create a coordinate variable.

        Args:
            name: Name of the coordinate
            long_name: Optional long name for the coordinate
            dimensions: List of dimension names that the coordinate is associated with
            data_type: Data type for the coordinate (defaults to FLOAT32)
            compressor: Compressor used for the variable (defaults to None)
            metadata: Optional metadata information for the coordinate

        Raises:
            ValueError: If no dimensions have been added yet.
                        If 'name' is not a non-empty string.
                        If 'dimensions' is not a non-empty list.
                        If the coordinate is already defined.
                        If any referenced dimension is not already defined.

        Returns:
            self: Returns self for method chaining
        """
        if self._state == _BuilderState.INITIAL:
            msg = "Must add at least one dimension before adding coordinates"
            raise ValueError(msg)
        if not name:
            msg = "'name' must be a non-empty string"
            raise ValueError(msg)
        if dimensions is None or not dimensions:
            msg = "'dimensions' must be a non-empty list"
            raise ValueError(msg)
        old_var = next((e for e in self._coordinates if e.name == name), None)
        # Validate that the coordinate is not already defined
        if old_var is not None:
            msg = "Adding coordinate with the same name twice is not allowed"
            raise ValueError(msg)

        # Resolve referenced dimensions strictly, except allow a single substitution with 'trace' if present.
        named_dimensions = []
        trace_dim = _get_named_dimension(self._dimensions, "trace")
        resolved_dim_names: list[str] = []
        trace_used = False
        missing_dims: list[str] = []
        for dim_name in dimensions:
            nd = _get_named_dimension(self._dimensions, dim_name)
            if nd is not None:
                if dim_name not in resolved_dim_names:
                    resolved_dim_names.append(dim_name)
                continue
            if trace_dim is not None and not trace_used and "trace" not in resolved_dim_names:
                resolved_dim_names.append("trace")
                trace_used = True
            else:
                missing_dims.append(dim_name)

        if missing_dims:
            msg = f"Pre-existing dimension named {missing_dims[0]!r} is not found"
            raise ValueError(msg)

        for resolved_name in resolved_dim_names:
            nd = _get_named_dimension(self._dimensions, resolved_name)
            if nd is None:
                msg = f"Pre-existing dimension named {resolved_name!r} is not found"
                raise ValueError(msg)
            named_dimensions.append(nd)

        coord = Coordinate(
            name=name,
            long_name=long_name,
            dimensions=named_dimensions,
            compressor=compressor,
            data_type=data_type,
            metadata=metadata,
        )
        self._coordinates.append(coord)

        # Add a coordinate variable to the dataset
        var_metadata = None if coord.metadata is None else VariableMetadata(**coord.metadata.model_dump())
        self.add_variable(
            name=coord.name,
            long_name=coord.long_name,
            dimensions=tuple(resolved_dim_names),  # resolved dimension names
            data_type=coord.data_type,
            compressor=compressor,
            coordinates=[name],  # Use the coordinate name as a reference
            metadata=var_metadata,
        )

        self._state = _BuilderState.HAS_COORDINATES
        return self

    def add_variable(  # noqa: PLR0913
        self,
        name: str,
        *,
        long_name: str = None,
        dimensions: tuple[str, ...],
        data_type: ScalarType | FixedStringType | StructuredType,
        compressor: Blosc | ZFP | None = None,
        coordinates: tuple[str, ...] | None = None,
        metadata: VariableMetadata | None = None,
    ) -> "MDIODatasetBuilder":
        """Add a variable after adding at least one dimension and, optionally, coordinate.

        This function must be called after all required dimensions are added via add_dimension()
        This function must be called after all required coordinates are added via add_coordinate().

        If this function is called with a single dimension name that matches the variable name,
        it will create a dimension variable. Dimension variables are special variables that
        represent sampling along a dimension.

        Args:
            name: Name of the variable
            long_name: Optional long name for the variable
            dimensions: List of dimension names that the variable is associated with
            data_type: Data type for the variable (defaults to FLOAT32)
            compressor: Compressor used for the variable (defaults to None)
            coordinates: List of coordinate names that the variable is associated with
                         (defaults to None, meaning no coordinates)
            metadata: Optional metadata information for the variable

        Raises:
            ValueError: If no dimensions have been added yet.
                        If 'name' is not a non-empty string.
                        If 'dimensions' is not a non-empty list.
                        If the variable is already defined.
                        If the name collides with an existing header variable.
                        If any referenced dimension is not already defined.
                        If any referenced coordinate is not already defined.

        Returns:
            self: Returns self for method chaining.
        """
        if self._state == _BuilderState.INITIAL:
            msg = "Must add at least one dimension before adding variables"
            raise ValueError(msg)
        if not name:
            msg = "'name' must be a non-empty string"
            raise ValueError(msg)
        if dimensions is None or not dimensions:
            msg = "'dimensions' must be a non-empty list"
            raise ValueError(msg)

        # Validate that the variable is not already defined
        old_var = next((e for e in self._variables if e.name == name), None)
        if old_var is not None:
            msg = "Adding variable with the same name twice is not allowed"
            raise ValueError(msg)

        # Validate that the name does not collide with an existing header
        # variable either (the symmetric check lives in add_header_variable)
        if next((e for e in self._header_variables if e.name == name), None) is not None:
            msg = f"Adding variable with the name {name!r} is not allowed: it collides with an existing header variable"
            raise ValueError(msg)

        # Validate that all referenced dimensions are already defined
        named_dimensions = []
        for dim_name in dimensions:
            nd = _get_named_dimension(self._dimensions, dim_name)
            if nd is None:
                msg = f"Pre-existing dimension named {dim_name!r} is not found"
                raise ValueError(msg)
            named_dimensions.append(nd)

        coordinate_objs: list[Coordinate] = []
        # Validate that all referenced coordinates are already defined
        if coordinates is not None:
            for coord in coordinates:
                c: Coordinate = next((c for c in self._coordinates if c.name == coord), None)
                if c is not None:
                    coordinate_objs.append(c)
                else:
                    msg = f"Pre-existing coordinate named {coord!r} is not found"
                    raise ValueError(msg)

        # If this is a dimension coordinate variable, embed the Coordinate into it
        if coordinates is not None and len(coordinates) == 1 and coordinates[0] == name:
            coordinates = coordinate_objs

        var = Variable(
            name=name,
            long_name=long_name,
            dimensions=named_dimensions,
            data_type=data_type,
            compressor=compressor,
            coordinates=coordinates,
            metadata=metadata,
        )
        self._variables.append(var)

        self._state = _BuilderState.HAS_VARIABLES
        return self

    def add_header_variable(
        self,
        name: str,
        *,
        long_name: str | None = None,
        dimensions: tuple[str, ...] = (),
        data_type: FixedStringType | Literal[ScalarType.BYTES240],
        attributes: dict[str, Any] | None = None,
    ) -> "MDIODatasetBuilder":
        """Add a metadata-only header variable.

        Unlike `add_variable`, header variables may be scalar: an empty
        `dimensions` tuple does not require any prior `add_dimension` call.
        Their content lives in `attributes`, not in array data.

        Shaped headers (non-empty `dimensions`) must reference dimensions
        registered via `add_dimension`: the root dimensions catalog built from
        that registry carries their standalone declarations.

        Args:
            name: Name of the header variable.
            long_name: Optional fully descriptive name for the header variable.
            dimensions: Dimension labels the header is associated with.
                Defaults to an empty tuple for a scalar header.
            data_type: Data type of the header. Only the string/bytes families
                are accepted: fixed strings ('U<n>' or 'S<n>') or the raw
                240-byte header type (ScalarType.BYTES240, 'V240').
            attributes: Optional user attributes as key/value pairs.

        Raises:
            ValueError: If 'name' is not a non-empty string.
                        If the name collides with an existing variable or
                        header variable.
                        If any referenced dimension is not already defined.

        Returns:
            self: Returns self for method chaining.
        """
        if not name:
            msg = "'name' must be a non-empty string"
            raise ValueError(msg)

        # Validate that the name does not collide with existing variables or header variables
        if next((e for e in self._variables if e.name == name), None) is not None:
            msg = f"Adding header variable with the name {name!r} is not allowed: it collides with an existing variable"
            raise ValueError(msg)
        if next((e for e in self._header_variables if e.name == name), None) is not None:
            msg = f"Adding header variable with the name {name!r} twice is not allowed"
            raise ValueError(msg)

        # Scalar headers (empty dimensions) skip dimension validation entirely;
        # shaped headers must reference dimensions registered via add_dimension.
        for dim_name in dimensions:
            nd = _get_named_dimension(self._dimensions, dim_name)
            if nd is None:
                msg = f"Pre-existing dimension named {dim_name!r} is not found"
                raise ValueError(msg)

        header_metadata = None if attributes is None else HeaderVariableMetadata(attributes=attributes)
        header = HeaderVariable(
            name=name,
            long_name=long_name,
            data_type=data_type,
            dimensions=list(dimensions),
            metadata=header_metadata,
        )
        self._header_variables.append(header)

        self._state = _BuilderState.HAS_VARIABLES
        return self

    def _build_root_dimensions(self) -> list[NamedDimension] | None:
        """Assemble the root dimensions catalog for build().

        Only standalone declarations are emitted: dimensions a shaped header
        references that no variable embeds as a NamedDimension. Dimensions
        anchored by variables stay inside the variables and are not duplicated
        into the root; identical declarations merge by registry construction.
        """
        if not self._header_variables:
            return None

        header_labels = {label for header in self._header_variables for label in header.dimensions}
        anchored = {
            dim.name for variable in self._variables for dim in variable.dimensions if isinstance(dim, NamedDimension)
        }

        standalone: list[NamedDimension] = []
        for dim in self._dimensions:
            if dim.name in anchored or dim.name not in header_labels:
                continue
            standalone.append(dim)

        unregistered = header_labels - anchored - {dim.name for dim in self._dimensions}
        if unregistered:
            msg = f"Pre-existing dimension named {sorted(unregistered)[0]!r} is not found"
            raise ValueError(msg)

        return standalone or None

    def build(self) -> Dataset:
        """Build the final dataset.

        This function must be called after at least one dimension is added via add_dimension(),
        or after at least one header variable is added via add_header_variable().
        It will create a Dataset object with all added dimensions, coordinates,
        variables, and header variables.

        Raises:
            ValueError: If no dimensions have been added yet.

        Returns:
            Dataset: The built dataset with all added dimensions, coordinates, and variables.
        """
        if self._state == _BuilderState.INITIAL:
            msg = "Must add at least one dimension before building"
            raise ValueError(msg)

        return Dataset(
            variables=self._variables,
            metadata=self._metadata,
            header_variables=self._header_variables or None,
            dimensions=self._build_root_dimensions(),
        )

    def __repr__(self) -> str:
        """Return a string representation of the builder."""
        dim_names = [d.name for d in self._dimensions]
        coord_names = [c.name for c in self._coordinates]
        var_names = [v.name for v in self._variables]
        header_names = [v.name for v in self._header_variables]
        return (
            f"MDIODatasetBuilder("
            f"name={self._metadata.name!r}, "
            f"state={self._state.name}, "
            f"dimensions={dim_names}, "
            f"coordinates={coord_names}, "
            f"variables={var_names}, "
            f"header_variables={header_names})"
        )

    def _repr_html_(self) -> str:
        """Return an HTML representation of the builder for Jupyter notebooks."""
        return dataset_builder_repr_html(self)
