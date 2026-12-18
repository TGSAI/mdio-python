"""Template method pattern implementation for MDIO v1 dataset template."""

from __future__ import annotations

import logging
from abc import ABC
from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import Any

from mdio.builder.dataset_builder import MDIODatasetBuilder
from mdio.builder.formatting_html import template_repr_html
from mdio.builder.schemas import compressors
from mdio.builder.schemas.chunk_grid import RegularChunkGrid
from mdio.builder.schemas.chunk_grid import RegularChunkShape
from mdio.builder.schemas.chunk_grid import resolve_chunk_shape
from mdio.builder.schemas.chunk_grid import validate_shape
from mdio.builder.schemas.chunk_grid import validate_shard_alignment
from mdio.builder.schemas.dtype import ScalarType
from mdio.builder.schemas.dtype import StructuredType
from mdio.builder.schemas.v1.units import AllUnitModel
from mdio.builder.schemas.v1.variable import CoordinateMetadata
from mdio.builder.schemas.v1.variable import VariableMetadata
from mdio.builder.templates.types import CoordinateSpec
from mdio.builder.templates.types import DimCoordinateTypes

if TYPE_CHECKING:
    from typing import Self

    from mdio.builder.schemas.v1.dataset import Dataset
    from mdio.builder.templates.types import SeismicDataDomain

logger = logging.getLogger(__name__)


def _validate_unit(name: str, unit: object) -> None:
    """Check units supplied by callers without static type checking."""
    if not isinstance(unit, AllUnitModel):
        msg = f"Unit {unit} for {name!r} is not an instance of `AllUnitModel`"
        raise ValueError(msg)


class AbstractDatasetTemplate(ABC):
    """Abstract base class that defines the template method for Dataset building factory.

    The template method defines the skeleton of the data processing algorithm, while allowing subclasses
    to override specific steps.
    """

    def __init__(self, data_domain: SeismicDataDomain) -> None:
        self._data_domain = data_domain.lower()

        if self._data_domain not in ["depth", "time"]:
            msg = "domain must be 'depth' or 'time'"
            raise ValueError(msg)

        self._dim_names: tuple[str, ...] = ()
        self._calculated_dims: tuple[str, ...] = ()
        self._physical_coord_names: tuple[str, ...] = ()
        self._logical_coord_names: tuple[str, ...] = ()
        self._var_chunk_shape: tuple[int, ...] = ()
        self._var_shard_shape: tuple[int, ...] | None = None
        # Temporary default sharded layout hooks; expected to be removed as sharded pipelines stabilize.
        self._default_sharded_chunk_shape: tuple[int, ...] | None = None
        self._default_sharded_shard_shape: tuple[int, ...] | None = None
        self.synthesize_missing_dims: tuple[str, ...] = ()

        self._builder: MDIODatasetBuilder | None = None
        self._chunk_grid: RegularChunkGrid | None = None
        self._dim_sizes: tuple[int, ...] = ()
        self._units: dict[str, AllUnitModel] = {}
        self.crs: str | None = None

    def __repr__(self) -> str:
        """Return a string representation of the template."""
        return (
            f"AbstractDatasetTemplate("
            f"name={self.name!r}, "
            f"data_domain={self._data_domain!r}, "
            f"spatial_dim_names={self.spatial_dimension_names}, "
            f"dim_names={self._dim_names}, "
            f"physical_coord_names={self._physical_coord_names}, "
            f"logical_coord_names={self._logical_coord_names}, "
            f"var_chunk_shape={self._var_chunk_shape}, "
            f"var_shard_shape={self._var_shard_shape}, "
            f"dim_sizes={self._dim_sizes}, "
            f"units={self._units}, "
            f"crs={self.crs!r})"
        )

    def _repr_html_(self) -> str:
        """Return an HTML representation of the template for Jupyter notebooks."""
        return template_repr_html(self)

    def declare_coordinate_specs(self) -> tuple[CoordinateSpec, ...]:
        """Declare the non-dimension coordinate specs (name, dims, dtype) for this template.

        The ingestion ``SchemaResolver`` uses these specs to determine which trace-header
        fields to read and how to rewrite coordinate dimensions under grid overrides.

        .. note::
            TEMPORARY (to be removed before the next minor release): these specs currently
            duplicate the non-dimension coordinates created in :meth:`_add_coordinates`.
            :meth:`build_dataset` validates that the two stay in sync (see
            :meth:`_validate_declared_coordinate_specs`). Once the ingestion pipeline builds
            datasets directly from the resolved schema, ``_add_coordinates`` will be derived
            from these specs and the duplication will disappear.

            The default implementation assumes every non-dimension coordinate spans **all**
            spatial dimensions. Subclasses whose coordinates span only a subset (or use a
            non-default dtype) must override this method, otherwise ``build_dataset`` raises.

        Returns:
            The declared non-dimension coordinate specs.
        """
        specs = [
            CoordinateSpec(
                name=coord_name,
                dimensions=self.spatial_dimension_names,
                dtype=ScalarType.FLOAT64,
            )
            for coord_name in self.physical_coordinate_names
        ]
        specs.extend(
            CoordinateSpec(
                name=coord_name,
                dimensions=self.spatial_dimension_names,
                dtype=ScalarType.UINT8 if coord_name == "gun" else ScalarType.INT32,
            )
            for coord_name in self.logical_coordinate_names
        )
        return tuple(specs)

    def declare_dim_coordinate_types(self) -> DimCoordinateTypes:
        """Declare data types for each dimension coordinate in this template.

        Returns:
            A dictionary mapping dimension name to ScalarType.
        """
        return dict.fromkeys(self.dimension_names, ScalarType.INT32)

    def _dim_dtype(self, name: str) -> ScalarType:
        """Return the declared dtype for a dimension coordinate.

        Args:
            name: The dimension name.

        Returns:
            The declared ScalarType, defaulting to INT32.
        """
        return self.declare_dim_coordinate_types().get(name, ScalarType.INT32)

    @property
    def _active_builder(self) -> MDIODatasetBuilder:
        """Return the builder initialized by build_dataset before running template hooks."""
        if self._builder is None:
            msg = "Template hooks require an initialized dataset builder."
            raise RuntimeError(msg)
        return self._builder

    def _add_dimension_coordinate(self, name: str) -> None:
        """Add a single dimension coordinate.

        Args:
            name: The dimension name.
        """
        self._active_builder.add_coordinate(
            name,
            dimensions=(name,),
            data_type=self._dim_dtype(name),
            metadata=CoordinateMetadata(units_v1=self.get_unit_by_key(name)),
        )

    def build_dataset(
        self,
        name: str,
        sizes: tuple[int, ...],
        header_dtype: StructuredType | None = None,
    ) -> Dataset:
        """Template method that builds the dataset.

        .. deprecated:: 1.2
            ``build_dataset`` is deprecated and is planned for removal in a future release. SEG-Y
            ingestion now builds datasets from a resolved schema via the schema-driven
            factory (:func:`mdio.ingestion.dataset_factory.build_mdio_dataset`); use
            :func:`mdio.segy_to_mdio` for ingestion.

        Args:
            name: The name of the dataset.
            sizes: The sizes of the dimensions.
            header_dtype: Optional structured headers for the dataset.

        Returns:
            Dataset: The constructed dataset

        Raises:  # noqa: DOC502
            ValueError: If chunk and shard shapes are incompatible or a coordinate already exists.
        """
        logger.warning(
            "AbstractDatasetTemplate.build_dataset is deprecated as of 1.2 and is planned for "
            "removal in a future release; SEG-Y ingestion builds datasets via the schema-driven factory. "
            "Use `mdio.segy_to_mdio` for ingestion."
        )
        previous = self._dim_sizes, self._chunk_grid, self._builder
        dataset = None
        self._dim_sizes = sizes
        try:
            # Preserve full-axis placeholders unless a legacy getter supplies its own shape.
            chunk_prop = getattr(type(self), "full_chunk_shape", None)
            base_prop = AbstractDatasetTemplate.__dict__["full_chunk_shape"]
            default_getter = isinstance(chunk_prop, property) and chunk_prop.fget is base_prop.fget
            chunks = self.configured_chunk_shape if default_getter else self.full_chunk_shape
            self._chunk_grid = RegularChunkGrid.resolved(chunks, self.full_shard_shape, sizes)
            dataset = self._build_dataset(name, header_dtype)
        finally:
            if dataset is None:
                self._dim_sizes, self._chunk_grid, self._builder = previous
        return dataset

    def _build_dataset(self, name: str, header_dtype: StructuredType | None) -> Dataset:
        """Run the template hooks with the current build's dimensions and chunk grid."""
        attributes = self._load_dataset_attributes() or {}
        attributes["defaultVariableName"] = self._default_variable_name
        self._builder = MDIODatasetBuilder(name=name, attributes=attributes, crs=self.crs)
        self._add_dimensions()
        self._add_coordinates()
        # Ensure any coordinates declared on the template but not added by _add_coordinates
        # are materialized with generic defaults. This handles coordinates added by grid overrides.
        for coord_name in self.coordinate_names:
            try:
                self._builder.add_coordinate(
                    name=coord_name,
                    dimensions=self.spatial_dimension_names,
                    data_type=ScalarType.FLOAT64,
                    compressor=compressors.Blosc(cname=compressors.BloscCname.zstd),
                    metadata=CoordinateMetadata(units_v1=self.get_unit_by_key(coord_name)),
                )
            except ValueError as exc:  # coordinate may already exist
                if "same name twice" not in str(exc):
                    raise
        self._validate_declared_coordinate_specs()
        self._add_variables()
        self._add_trace_mask()

        if header_dtype is not None:
            self._add_trace_headers(header_dtype)

        return self._builder.build()

    def add_units(self, units: dict[str, AllUnitModel]) -> None:
        """Add an arbitrary number of units to the template, extending the existing ones."""
        for name, unit in units.items():
            _validate_unit(name, unit)
        self._units |= units

    def _validate_declared_coordinate_specs(self) -> None:
        """Fail the build if :meth:`declare_coordinate_specs` drifted from the built coordinates.

        TEMPORARY (to be removed before the next minor release): while
        :meth:`declare_coordinate_specs` duplicates the non-dimension coordinates created in
        :meth:`_add_coordinates`, this guard ensures the two never diverge in name, dimensions,
        or dtype. The ingestion ``SchemaResolver`` trusts the declared specs, so silent drift
        would corrupt resolved schemas. The check runs for every template (built-in and
        user-defined) on every ``build_dataset`` call. It is removed once ``_add_coordinates``
        is derived from the resolved schema and the duplication no longer exists.

        Raises:
            ValueError: If the declared specs do not match the built non-dimension coordinates.
        """
        dim_names = set(self._dim_names)
        built = {coord.name: coord for coord in self._active_builder._coordinates if coord.name not in dim_names}
        declared = {spec.name: spec for spec in self.declare_coordinate_specs()}

        if set(declared) != set(built):
            built_only = sorted(set(built) - set(declared))
            declared_only = sorted(set(declared) - set(built))
            msg = (
                f"declare_coordinate_specs() for template {self.name!r} is out of sync with the "
                f"coordinates built by _add_coordinates(). Built but not declared: {built_only}. "
                f"Declared but not built: {declared_only}. Override declare_coordinate_specs() so "
                f"it matches the non-dimension coordinates this template creates."
            )
            raise ValueError(msg)

        for coord_name, spec in declared.items():
            coord = built[coord_name]
            built_dims = tuple(dim if isinstance(dim, str) else dim.name for dim in coord.dimensions)
            if built_dims != spec.dimensions:
                msg = (
                    f"declare_coordinate_specs() for template {self.name!r} declares coordinate "
                    f"{coord_name!r} over dimensions {spec.dimensions}, but _add_coordinates() built "
                    f"it over {built_dims}."
                )
                raise ValueError(msg)
            if coord.data_type != spec.dtype:
                msg = (
                    f"declare_coordinate_specs() for template {self.name!r} declares coordinate "
                    f"{coord_name!r} as {spec.dtype}, but _add_coordinates() built it as "
                    f"{coord.data_type}."
                )
                raise ValueError(msg)

    @property
    def name(self) -> str:
        """Returns the name of the template."""
        return self._name

    @property
    def default_variable_name(self) -> str:
        """Returns the name of the trace variable."""
        return self._default_variable_name

    @property
    def trace_domain(self) -> str:
        """Returns the name of the trace domain."""
        return self._data_domain

    @property
    def spatial_dimension_names(self) -> tuple[str, ...]:
        """Returns the names of the dimensions excluding the last axis."""
        return self._dim_names[:-1]

    @property
    def dimension_names(self) -> tuple[str, ...]:
        """Returns the names of the dimensions."""
        return self._dim_names

    @property
    def calculated_dimension_names(self) -> tuple[str, ...]:
        """Returns the names of the calculated dimensions."""
        return self._calculated_dims

    @property
    def physical_coordinate_names(self) -> tuple[str, ...]:
        """Returns the names of the physical (world) coordinates."""
        return self._physical_coord_names

    @property
    def logical_coordinate_names(self) -> tuple[str, ...]:
        """Returns the names of the logical (grid) coordinates."""
        return self._logical_coord_names

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """Returns names of all coordinates."""
        return self._physical_coord_names + self._logical_coord_names

    @property
    def configured_chunk_shape(self) -> tuple[int, ...]:
        """Return the size-independent chunk configuration, preserving ``-1`` for full axes.

        Override this property to customize chunking for ingestion and ``build_dataset``.
        It must not depend on the sizes of a previous build.
        """
        return self._var_chunk_shape

    @property
    def full_chunk_shape(self) -> tuple[int, ...]:
        """Return the configured shape expanded against current or last successful build sizes.

        Legacy overrides see the current sizes during ``build_dataset``. Ingestion reads
        ``configured_chunk_shape`` directly and does not call this getter.
        """
        shape = self.configured_chunk_shape
        if len(self._dim_sizes) != len(self._dim_names):
            return shape
        return resolve_chunk_shape(shape, self._dim_sizes)

    @full_chunk_shape.setter
    def full_chunk_shape(self, shape: tuple[int, ...]) -> None:
        """Sets the chunk shape for the variables."""
        validate_shape(shape, "chunk_shape", expected_ndim=len(self._dim_names))
        self._var_chunk_shape = shape

    @property
    def full_shard_shape(self) -> tuple[int, ...] | None:
        """Returns the shard shape for the variables, or None when disabled."""
        return self._var_shard_shape

    @full_shard_shape.setter
    def full_shard_shape(self, shape: tuple[int, ...] | None) -> None:
        """Sets the shard shape for the variables."""
        if shape is not None:
            validate_shape(shape, "shard_shape", expected_ndim=len(self._dim_names))
        self._var_shard_shape = shape

    def use_sharded_layout(self) -> Self:
        """Apply this template's suggested inner chunk and shard shapes.

        .. note::
            Temporary API: this method and the default sharded shape attributes
            (``_default_sharded_chunk_shape`` and ``_default_sharded_shard_shape``) are expected
            to be removed as the new sharded pipelines stabilize.

        Returns:
            This template instance with ``full_chunk_shape`` and ``full_shard_shape`` updated.

        Raises:
            ValueError: If this template does not define a default sharded layout or its
                configured shapes are invalid.
        """
        chunks = self._default_sharded_chunk_shape
        shards = self._default_sharded_shard_shape
        if chunks is None or shards is None:
            msg = (
                f"Template {self.name!r} does not define a default sharded layout; "
                "set `full_chunk_shape` and `full_shard_shape` explicitly."
            )
            raise ValueError(msg)
        expected_ndim = len(self._dim_names)
        validate_shape(chunks, "chunk_shape", expected_ndim=expected_ndim)
        validate_shape(shards, "shard_shape", expected_ndim=expected_ndim)
        validate_shard_alignment(chunks, shards)
        self._var_chunk_shape = chunks
        self._var_shard_shape = shards
        return self

    @property
    @abstractmethod
    def _name(self) -> str:
        """Abstract method to get the name of the template.

        Must be implemented by subclasses.

        Returns:
            The name of the template
        """

    @property
    def _default_variable_name(self) -> str:
        """Get the name of the data variable.

        A virtual method that subclasses can overwrite to return a
        custom data variable name.

        Returns:
            The name of the data variable
        """
        return "amplitude"

    @abstractmethod
    def _load_dataset_attributes(self) -> dict[str, Any]:
        """Abstract method to load dataset attributes.

        Must be implemented by subclasses.

        Returns:
            The dataset attributes as a dictionary
        """

    @property
    def units(self) -> dict[str, AllUnitModel]:
        """Return a copy of the template's configured units.

        Read-only view for collaborators (e.g. ingestion unit resolution) so they do not
        reach into the private ``_units`` mapping.
        """
        return dict(self._units)

    def get_unit_by_key(self, key: str) -> AllUnitModel | None:
        """Get units by variable/dimension/coordinate name. Returns None if not found."""
        return self._units.get(key, None)

    def _add_dimensions(self) -> None:
        """Add custom dimensions.

        A virtual method that subclasses can overwrite to add custom dimensions.
        Uses the class field 'builder' to add dimensions to the dataset.
        """
        for name, size in zip(self._dim_names, self._dim_sizes, strict=True):
            self._active_builder.add_dimension(name, size)

    def _add_coordinates(self) -> None:
        """Add custom coordinates.

        A virtual method that subclasses can overwrite to add custom coordinates.
        Uses the class field 'builder' to add coordinates to the dataset.
        """
        # Add dimension coordinates
        for name in self._dim_names:
            self._add_dimension_coordinate(name)

        # Add non-dimension coordinates
        # Note: coordinate_names may be modified at runtime by grid overrides,
        # so we need to handle dynamic additions gracefully
        for name in self.coordinate_names:
            try:
                self._active_builder.add_coordinate(
                    name=name,
                    dimensions=self.spatial_dimension_names,
                    data_type=ScalarType.FLOAT64,
                    compressor=compressors.Blosc(cname=compressors.BloscCname.zstd),
                    metadata=CoordinateMetadata(units_v1=self.get_unit_by_key(name)),
                )
            except ValueError as exc:
                # Coordinate may already exist from subclass override
                if "same name twice" not in str(exc):
                    raise

    def _add_trace_mask(self) -> None:
        """Add trace mask variable."""
        self._active_builder.add_variable(
            name="trace_mask",
            dimensions=self.spatial_dimension_names,
            data_type=ScalarType.BOOL,
            compressor=compressors.Blosc(cname=compressors.BloscCname.zstd),  # also default in zarr3
            coordinates=self.coordinate_names,
        )

    def _add_trace_headers(self, header_dtype: StructuredType) -> None:
        """Add trace headers variable."""
        if self._chunk_grid is None:
            msg = "Trace headers require a resolved chunk grid."
            raise RuntimeError(msg)
        spatial_chunks = self._chunk_grid.configuration.chunk_shape[:-1]
        chunk_grid = RegularChunkGrid(configuration=RegularChunkShape(chunk_shape=spatial_chunks))
        self._active_builder.add_variable(
            name="headers",
            dimensions=self.spatial_dimension_names,
            data_type=header_dtype,
            compressor=compressors.Blosc(cname=compressors.BloscCname.zstd),  # also default in zarr3
            coordinates=self.coordinate_names,
            metadata=VariableMetadata(chunk_grid=chunk_grid),
        )

    def _add_variables(self) -> None:
        """Add custom variables.

        A virtual method that can be overwritten by subclasses to add custom variables.
        Uses the class field 'builder' to add variables to the dataset.
        """
        unit = self.get_unit_by_key(self._default_variable_name)
        self._active_builder.add_variable(
            name=self.default_variable_name,
            dimensions=self._dim_names,
            data_type=ScalarType.FLOAT32,
            compressor=compressors.Blosc(cname=compressors.BloscCname.zstd),  # also default in zarr3
            coordinates=self.coordinate_names,
            metadata=VariableMetadata(chunk_grid=self._chunk_grid, units_v1=unit),
        )
