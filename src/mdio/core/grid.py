"""Grid abstraction with serializers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import zarr
from zarr.codecs import BloscCodec
from zarr.codecs.numcodecs import Blosc

from mdio.constants import UINT32_MAX
from mdio.constants import ZarrFormat
from mdio.core.utils_write import get_constrained_chunksize

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from typing import Any

    from zarr import Array as ZarrArray

    from mdio.core import Dimension


@dataclass
class Grid:
    """N-dimensional grid class for managing bounds and increments.

    This class encapsulates an N-dimensional grid, storing dimension information and optional
    mapping and live mask arrays for trace indexing. It provides access to dimension names, shape,
    and number of dimensions as computed attributes.

    Args:
        dims: List of Dimension instances defining the grid axes.
        map: Optional Zarr array for trace mapping. Defaults to None.
        live_mask: Optional Zarr array indicating live traces. Defaults to None.

    Attributes:
        dims: List of Dimension instances defining the grid axes.
        map: Optional Zarr array for trace mapping, or None if not set.
        live_mask: Optional Zarr array indicating live traces, or None if not set.

    Notes:
        Computed attributes available after initialization:
        - `dim_names`: Tuple of dimension names.
        - `shape`: Tuple of dimension sizes.
        - `ndim`: Number of dimensions.

    Example:
        >>> from mdio.core import Dimension
        >>> dims = [Dimension(name="x", min=0, max=100, step=10)]
        >>> grid = Grid(dims)
        >>> grid.dim_names
        ('x',)
        >>> grid.shape
        (11,)
    """

    dims: list[Dimension]
    map: ZarrArray[Any] | None = None
    live_mask: ZarrArray[Any] | None = None

    _TARGET_MEMORY_PER_BATCH = 1 * 1024**3  # 1GB target for batch processing
    _INTERNAL_CHUNK_SIZE_TARGET = 10 * 1024**2  # 10MB target for chunks
    _VINDEX_WORKING_SET_MULTIPLIER = 8  # ~5.4x owned bytes measured; 8x headroom

    def __post_init__(self) -> None:
        """Initialize derived attributes."""
        self.dim_names = tuple(dim.name for dim in self.dims)
        self.shape = tuple(dim.size for dim in self.dims)
        self.ndim = len(self.dims)

    def __getitem__(self, item: int) -> Dimension:
        """Get a dimension by index."""
        return self.dims[item]

    def __setitem__(self, key: int, value: Dimension) -> None:
        """Set a dimension by index."""
        self.dims[key] = value

    def select_dim(self, name: str) -> Dimension:
        """Get a dimension by name."""
        if name not in self.dim_names:
            msg = f"Invalid dimension name '{name}'. Available dimensions: {self.dim_names}."
            raise ValueError(msg)
        index = self.dim_names.index(name)
        return self.dims[index]

    def get_min(self, name: str) -> float:
        """Get minimum value of a dimension by name."""
        value: float = np.asarray(self.select_dim(name).min()).item()
        return value

    def get_max(self, name: str) -> float:
        """Get maximum value of a dimension by name."""
        value: float = np.asarray(self.select_dim(name).max()).item()
        return value

    @property
    def trace_map(self) -> ZarrArray[Any]:
        """Return the trace mapping after grid construction."""
        if self.map is None:
            msg = "Trace mapping requires Grid.build_map() first."
            raise RuntimeError(msg)
        return self.map

    def build_map(self, index_headers: np.ndarray) -> None:
        """Build trace mapping and live mask from header indices.

        Args:
            index_headers: Header array containing dimension indices.
        """
        # Determine data type for map based on grid size
        grid_size = np.prod(self.shape[:-1], dtype=np.uint64)
        map_dtype = np.uint64 if grid_size > UINT32_MAX else np.uint32
        fill_value = np.iinfo(map_dtype).max

        # Initialize Zarr arrays
        live_shape = self.shape[:-1]
        chunks = get_constrained_chunksize(
            shape=live_shape,
            dtype=map_dtype,
            max_bytes=self._INTERNAL_CHUNK_SIZE_TARGET,
        )

        zarr_format = zarr.config.get("default_zarr_format")

        common_kwargs: dict[str, Any] = {"shape": live_shape, "chunks": chunks, "store": None}
        if zarr_format == ZarrFormat.V2:
            common_kwargs["compressors"] = Blosc(cname="zstd")
        else:
            common_kwargs["compressors"] = BloscCodec(cname="zstd")

        self.map = zarr.create_array(fill_value=fill_value, dtype=map_dtype, **common_kwargs)
        self.live_mask = zarr.create_array(fill_value=0, dtype=bool, **common_kwargs)

        # Calculate batch size
        memory_per_trace_index = (
            (self.ndim - 1) * np.dtype(np.intp).itemsize + np.dtype(map_dtype).itemsize
        ) * self._VINDEX_WORKING_SET_MULTIPLIER
        batch_size = max(1, int(self._TARGET_MEMORY_PER_BATCH / memory_per_trace_index))
        total_live_traces = index_headers.size
        logger.debug("Building trace map: %d traces, %d per batch", total_live_traces, batch_size)

        # Process headers in batches
        for start in range(0, total_live_traces, batch_size):
            end = min(start + batch_size, total_live_traces)
            live_dim_indices = tuple(
                np.searchsorted(dim.coords, index_headers[dim.name][start:end]) for dim in self.dims[:-1]
            )

            # Assign trace indices
            trace_indices = np.arange(start, end, dtype=map_dtype)

            self.map.vindex[live_dim_indices] = trace_indices

        for block_id in np.ndindex(*self.map.cdata_shape):
            chunk_live = self.map.blocks[block_id] != self.map.fill_value
            if chunk_live.any():
                self.live_mask.blocks[block_id] = chunk_live
