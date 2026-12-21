"""Convert MDIO v1 schema Dataset to Xarray DataSet and write it in Zarr."""

import numcodecs
import numpy as np
import zarr
from dask import array as dask_array
from dask.array.core import normalize_chunks
from numcodecs import Blosc as numcodecs_Blosc
from xarray import DataArray as xr_DataArray
from xarray import Dataset as xr_Dataset
from zarr.codecs import BloscCodec as zarr_BloscCodec
from zarr.codecs.numcodecs import ZFPY as zarr_ZFPY  # noqa: N811

from mdio.builder.schemas.chunk_grid import RegularChunkGrid
from mdio.builder.schemas.compressors import ZFP as mdio_ZFP  # noqa: N811
from mdio.builder.schemas.compressors import Blosc as mdio_Blosc
from mdio.builder.schemas.dimension import NamedDimension
from mdio.builder.schemas.dtype import FixedStringType
from mdio.builder.schemas.dtype import ScalarType
from mdio.builder.schemas.dtype import StructuredType
from mdio.builder.schemas.dtype import is_fixed_string
from mdio.builder.schemas.v1.dataset import Dataset
from mdio.builder.schemas.v1.variable import Coordinate
from mdio.builder.schemas.v1.variable import HeaderVariable
from mdio.builder.schemas.v1.variable import Variable
from mdio.constants import ZarrFormat
from mdio.constants import fill_value_map
from mdio.converters.type_converter import to_numpy_dtype


def _import_numcodecs_zfpy() -> "type[numcodecs.ZFPY]":
    """Helper to import the optional dependency at runtime."""
    from numcodecs import ZFPY as numcodecs_ZFPY  # noqa: PLC0415, N811

    return numcodecs_ZFPY


def _get_all_named_dimensions(dataset: Dataset) -> dict[str, NamedDimension]:
    """Get all NamedDimensions from the dataset root catalog and variables.

    This function returns a dictionary of NamedDimensions, merging the root
    ``dimensions`` catalog with the dimensions embedded by variables. A name
    declared with different sizes in the two sources is a conflict and raises.

    Args:
        dataset: The MDIO Dataset to extract NamedDimensions from.

    Note:
        The Dataset Builder ensures that all dimensions are resolvable by always embedding
        dimensions as NamedDimension and never as str.
        If the dataset is created in a different way, some dimensions may be specified as
        dimension names (str) instead of NamedDimension. In this case, we will try to resolve
        them to NamedDimension, but if the dimension is not found, it will be skipped.
        It is the responsibility of the Dataset creator to ensure that all dimensions are
        resolvable at the Dataset level.

    Returns:
        A dictionary mapping dimension names to NamedDimension instances.

    Raises:
        ValueError: If the root catalog and a variable embed the same dimension
            name with conflicting sizes.
    """
    all_named_dims: dict[str, NamedDimension] = {}
    for dim in dataset.dimensions or []:
        existing = all_named_dims.get(dim.name)
        if existing is not None and existing.size != dim.size:
            msg = (
                f"Dimension {dim.name!r} has conflicting sizes: root catalog "
                f"declares {existing.size} and {dim.size} for the same name"
            )
            raise ValueError(msg)
        all_named_dims[dim.name] = dim
    for v in dataset.variables:
        if v.dimensions is not None:
            for d in v.dimensions:
                if isinstance(d, NamedDimension):
                    existing = all_named_dims.get(d.name)
                    if existing is not None and existing.size != d.size:
                        msg = (
                            f"Dimension {d.name!r} has conflicting sizes: root catalog "
                            f"declares {existing.size}, variable {v.name!r} embeds {d.size}"
                        )
                        raise ValueError(msg)
                    all_named_dims[d.name] = d
                else:
                    pass
    return all_named_dims


def _get_dimension_names(var: Variable) -> list[str]:
    """Get the names of dimensions for a variable.

    Note:
        We expect that Datasets produced by DatasetBuilder has all dimensions
        embedded as NamedDimension, but we also support dimension name strings for
        compatibility with Dataset produced in a different way.
    """
    dim_names: list[str] = []
    if var.dimensions is not None:
        for d in var.dimensions:
            if isinstance(d, NamedDimension):
                dim_names.append(d.name)
            elif isinstance(d, str):
                dim_names.append(d)
    return dim_names


def _get_coord_names(var: Variable) -> list[str]:
    """Get the names of coordinates for a variable."""
    coord_names: list[str] = []
    if var.coordinates is not None:
        for c in var.coordinates:
            if isinstance(c, Coordinate):
                coord_names.append(c.name)
            elif isinstance(c, str):
                coord_names.append(c)
    return coord_names


def _get_zarr_shape(var: Variable, all_named_dims: dict[str, NamedDimension]) -> tuple[int, ...]:
    """Get the shape of a variable for Zarr storage.

    Note:
        We expect that Datasets produced by DatasetBuilder has all dimensions
        embedded as NamedDimension, but we also support dimension name strings for
        compatibility with Dataset produced in a different way.
    """
    shape: list[int] = []
    for dim in var.dimensions:
        if isinstance(dim, NamedDimension):
            shape.append(dim.size)
        if isinstance(dim, str):
            named_dim = all_named_dims.get(dim)
            if named_dim is None:
                err = f"Dimension named '{dim}' can't be resolved to a NamedDimension."
                raise ValueError(err)
            shape.append(named_dim.size)
    return tuple(shape)


def _get_zarr_chunks(var: Variable, all_named_dims: dict[str, NamedDimension]) -> tuple[int, ...]:
    """Get the chunk shape for a variable, defaulting to its shape if no chunk grid is defined."""
    if var.metadata is not None and var.metadata.chunk_grid is not None:
        return var.metadata.chunk_grid.configuration.chunk_shape
    # Default to full shape if no chunk grid is defined
    return _get_zarr_shape(var, all_named_dims=all_named_dims)


def _get_header_zarr_shape(header: HeaderVariable, all_named_dims: dict[str, NamedDimension]) -> tuple[int, ...]:
    """Get the shape of a header variable for Zarr storage.

    Header variables always carry their dimensions as string labels; resolve
    them against the dataset's registered dimensions. A scalar header has no
    dimensions and gets a rank-0 shape.
    """
    shape: list[int] = []
    for dim in header.dimensions:
        named_dim = all_named_dims.get(dim)
        if named_dim is None:
            err = f"Dimension named '{dim}' can't be resolved to a NamedDimension."
            raise ValueError(err)
        shape.append(named_dim.size)
    return tuple(shape)


def _build_header_data_arrays(
    mdio_ds: Dataset,
    all_named_dims: dict[str, NamedDimension],
    data_arrays: dict[str, xr_DataArray],
) -> dict[str, xr_DataArray]:
    """Build the data arrays for the dataset's header variables.

    Header variables are metadata-only: their content lives in their
    attributes, so the backing arrays are constant placeholders. No
    chunk-grid or compressor encoding is emitted for them.
    """
    header_arrays: dict[str, xr_DataArray] = {}
    for header in mdio_ds.header_variables or []:
        if header.name in data_arrays or header.name in header_arrays:
            err = f"Header variable named '{header.name}' collides with an existing variable or header variable."
            raise ValueError(err)
        shape = _get_header_zarr_shape(header, all_named_dims)
        dtype = to_numpy_dtype(header.data_type)
        # A None fill_value here would persist garbage: dask casts None to the
        # 'None' string for U/S dtypes, and V240 chunks evaluate to an
        # uncallable curry that crashes to_zarr. Use the same typed fill
        # values the variable pass uses.
        fill_value = _get_fill_value(header.data_type)
        data = dask_array.full(shape=shape, dtype=dtype, chunks=shape, fill_value=fill_value)

        header_array = xr_DataArray(data, dims=tuple(header.dimensions))
        if header.metadata is not None and header.metadata.attributes is not None:
            header_array.attrs.update(header.metadata.attributes)
        if header.long_name:
            header_array.attrs["long_name"] = header.long_name
        header_arrays[header.name] = header_array
    return header_arrays


def validate_zarr_v3_for_sharding(variable_name: str, zarr_format: int | None = None) -> None:
    """Raise ``ValueError`` if Zarr v3 sharding is requested while Zarr v2 is configured."""
    resolved_format = zarr.config.get("default_zarr_format") if zarr_format is None else zarr_format
    if resolved_format == ZarrFormat.V2:
        msg = f"Variable {variable_name!r} requests Zarr v3 sharding, but the configured store format is v2."
        raise ValueError(msg)


def _get_zarr_shards(var: Variable) -> tuple[int, ...] | None:
    """Get the shard (storage-object) shape for a variable, or None when it isn't sharded."""
    if var.metadata is not None and isinstance(var.metadata.chunk_grid, RegularChunkGrid):
        return var.metadata.chunk_grid.configuration.shard_shape
    return None


def _compressor_to_encoding(
    compressor: mdio_Blosc | mdio_ZFP | None,
) -> dict[str, "zarr.codecs.Blosc | numcodecs.Blosc | numcodecs.ZFPY | zarr.codecs.ZFPY | None"] | None:
    """Convert a compressor to a numcodecs compatible format."""
    if compressor is None:
        return None

    if not isinstance(compressor, (mdio_Blosc, mdio_ZFP)):
        msg = f"Unsupported compressor model: {type(compressor)}"
        raise TypeError(msg)

    is_v2 = zarr.config.get("default_zarr_format") == ZarrFormat.V2
    kwargs = compressor.model_dump(exclude={"name"}, mode="json")

    if isinstance(compressor, mdio_Blosc):
        if is_v2 and kwargs["shuffle"] is None:
            kwargs["shuffle"] = -1
        codec_cls = numcodecs_Blosc if is_v2 else zarr_BloscCodec
        return {"compressors": codec_cls(**kwargs)}

    # must be ZFP beyond here
    try:
        numcodecs_ZFPY = _import_numcodecs_zfpy()  # noqa: N806
    except ImportError as e:
        msg = "The 'zfpy' package is required for lossy compression. Install via 'pip install multidimio[lossy]'."
        raise ImportError(msg) from e

    kwargs["mode"] = compressor.mode.int_code
    if is_v2:
        return {"compressors": numcodecs_ZFPY(**kwargs)}
    return {"serializer": zarr_ZFPY(**kwargs), "compressors": None}


def _get_fill_value(
    data_type: ScalarType | FixedStringType | StructuredType,
) -> int | float | complex | bytes | str | np.void | None:
    """Get the fill value for a given data type."""
    if isinstance(data_type, ScalarType):
        return fill_value_map.get(data_type)
    if isinstance(data_type, StructuredType):
        return np.zeros(1, dtype=to_numpy_dtype(data_type))[0]
    if is_fixed_string(data_type):
        numpy_dtype = to_numpy_dtype(data_type)
        if numpy_dtype.kind == "S":
            return b"\x00" * numpy_dtype.itemsize
        return ""
    # If we do not have a fill value for this type, use None
    return None


def _build_data_array(v: Variable, all_named_dims: dict[str, NamedDimension]) -> xr_DataArray:
    """Build a single lazy Xarray DataArray with Zarr encoding for a schema Variable.

    Args:
        v: Schema variable definition.
        all_named_dims: Lookup map of resolved named dimensions.

    Returns:
        Configured Xarray DataArray with lazy Dask backing and Zarr encoding.

    Raises:  # noqa: DOC502
        ValueError: If the variable requests Zarr v3 sharding while Zarr v2 is configured.
    """
    shape = _get_zarr_shape(v, all_named_dims=all_named_dims)
    dtype = to_numpy_dtype(v.data_type)
    original_chunks = _get_zarr_chunks(v, all_named_dims=all_named_dims)
    shards = _get_zarr_shards(v)

    lazy_chunks = original_chunks
    if shards is not None:
        # Sharded: Dask blocks MUST align to shard boundaries so xarray's to_zarr safe-chunks
        # guard accepts parallel writes without overlapping multiple Dask chunks.
        lazy_chunks = shards
    elif shape != original_chunks:
        auto_chunks = normalize_chunks("auto", shape=shape, dtype=dtype, previous_chunks=original_chunks)
        uniform_auto = tuple(dim_chunks[0] for dim_chunks in auto_chunks)
        lazy_chunks = tuple(max(auto, orig) for auto, orig in zip(uniform_auto, original_chunks, strict=True))

    data = dask_array.full(shape=shape, dtype=dtype, chunks=lazy_chunks, fill_value=_get_fill_value(v.data_type))
    data_array = xr_DataArray(data, dims=_get_dimension_names(v))

    if v.metadata is not None:
        metadata_dict = v.metadata.model_dump(exclude_none=True, mode="json", exclude={"chunk_grid"})
        data_array.attrs.update(metadata_dict)
    if v.long_name:
        data_array.attrs["long_name"] = v.long_name

    zarr_format = zarr.config.get("default_zarr_format")
    fill_value_key = "_FillValue" if zarr_format == ZarrFormat.V2 else "fill_value"
    fill_value = _get_fill_value(v.data_type) if v.name != "headers" else None
    encoding: dict[str, object] = {
        "chunks": original_chunks,
        fill_value_key: fill_value,
    }

    if shards is not None:
        validate_zarr_v3_for_sharding(v.name, zarr_format=zarr_format)
        encoding["shards"] = shards

    compressor_encodings = _compressor_to_encoding(v.compressor)
    if compressor_encodings is not None:
        encoding.update(compressor_encodings)

    if zarr_format == ZarrFormat.V2:
        encoding["chunk_key_encoding"] = {"name": "v2", "configuration": {"separator": "/"}}

    data_array.encoding = encoding
    return data_array


def to_xarray_dataset(mdio_ds: Dataset) -> xr_Dataset:
    """Build an XArray dataset with correct dimensions and dtypes.

    This function constructs the underlying data structure for an XArray dataset,
    handling dimension mapping, data types, and metadata organization.

    Args:
        mdio_ds: The source MDIO dataset to construct from.

    Notes:
        - Using dask.array.zeros for lazy evaluation to prevent eager memory allocation
          while maintaining support for structured dtypes

    Returns:
        The constructed dataset with proper MDIO structure and metadata.
    """
    all_named_dims = _get_all_named_dimensions(mdio_ds)
    data_arrays = {v.name: _build_data_array(v, all_named_dims) for v in mdio_ds.variables}

    # Second pass: Add non-dimension coordinates to the data arrays
    for v in mdio_ds.variables:
        da = data_arrays[v.name]
        non_dim_coords_names = set(_get_coord_names(v)) - set(_get_dimension_names(v)) - {v.name}
        non_dim_coords_dict = {name: data_arrays[name] for name in non_dim_coords_names}
        if non_dim_coords_dict:
            # NOTE: here is a gotcha: assign_coords() does not update in-place,
            # but returns an updated instance!
            data_arrays[v.name] = da.assign_coords(non_dim_coords_dict)

    # Header variables pass: metadata-only arrays whose content lives in their
    # attributes. No chunk-grid or compressor encoding is emitted for them.
    data_arrays.update(_build_header_data_arrays(mdio_ds, all_named_dims, data_arrays))

    xr_ds = xr_Dataset(data_arrays)
    if mdio_ds.metadata is not None:
        xr_ds.attrs["apiVersion"] = mdio_ds.metadata.api_version
        xr_ds.attrs["createdOn"] = str(mdio_ds.metadata.created_on)
        xr_ds.attrs["name"] = mdio_ds.metadata.name
        if mdio_ds.metadata.attributes:
            xr_ds.attrs["attributes"] = mdio_ds.metadata.attributes
        if mdio_ds.metadata.crs is not None:
            xr_ds.attrs["crs"] = mdio_ds.metadata.crs

    return xr_ds
