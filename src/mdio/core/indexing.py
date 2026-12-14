"""Indexing logic."""

from __future__ import annotations

import itertools
from math import ceil
from math import prod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence


class ChunkIterator:
    """Chunk iterator for multi-dimensional arrays.

    This iterator takes an array shape and chunks and every time it is iterated, it returns
    a dictionary (if dimensions are provided) or a tuple of slices that align with
    chunk boundaries. When dimensions are provided, they are used as the dictionary keys.

    Args:
        shape: The shape of the array.
        chunks: The chunk sizes for each dimension.
        dim_names: The names of the array dimensions, to be used with DataArray.isel().
                   If the dim_names are not provided, a tuple of the slices will be returned.

    Attributes:             # noqa: DOC602
        arr_shape: Shape of the array.
        len_chunks: Length of chunks in each dimension.
        dim_chunks: Number of chunks in each dimension.
        num_chunks: Total number of chunks.

    Examples:
        >> chunks = (3, 4, 5)
        >> shape = (5, 11, 19)
        >> dims = ["inline", "crossline", "depth"]
        >>
        >> iter = ChunkIterator(shape=shape, chunks=chunks, dim_names=dims)
        >> for i in range(13):
        >>    region = iter.__next__()
        >> print(region)
        { "inline": slice(3,6, None), "crossline": slice(0,4, None), "depth": slice(0,5, None) }

        >> iter = ChunkIterator(shape=shape, chunks=chunks, dim_names=None)
        >> for i in range(13):
        >>    region = iter.__next__()
        >> print(region)
        (slice(3,6,None), slice(0,4,None), slice(0,5,None))
    """

    def __init__(self, shape: tuple[int, ...], chunks: tuple[int, ...], dim_names: Sequence[str] | None = None) -> None:
        self.arr_shape = tuple(shape)
        self.len_chunks = tuple(chunks)
        self.dims = dim_names

        self.dim_chunks = tuple(ceil(size / step) for size, step in zip(self.arr_shape, self.len_chunks, strict=True))
        self.num_chunks = prod(self.dim_chunks)
        self._starts = itertools.product(*(range(0, size, step) for size, step in zip(shape, chunks, strict=True)))

    def _slices(self, origin: tuple[int, ...]) -> tuple[slice, ...]:
        return tuple(
            slice(i, min(i + step, size)) for i, step, size in zip(origin, self.len_chunks, self.arr_shape, strict=True)
        )

    def iter_slices(self) -> Iterator[tuple[slice, ...]]:
        """Iterate remaining chunks as positional slices regardless of dimension names."""
        return map(self._slices, self._starts)

    def __iter__(self) -> ChunkIterator:
        """Iteration context."""
        return self

    def __len__(self) -> int:
        """Get total number of chunks."""
        return self.num_chunks

    def __next__(self) -> dict[str, slice] | tuple[slice, ...]:
        """Return the next chunk, optionally keyed by dimension name."""
        slices = self._slices(next(self._starts))
        return dict(zip(self.dims, slices, strict=False)) if self.dims else slices
