"""Plan C-order SEG-Y offsets and shard-local masks without materializing the whole grid."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from dask.array import Array as DaskArray

from mdio.core.indexing import ChunkIterator

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray
    from zarr import Array as zarr_Array

logger = logging.getLogger(__name__)
_MASK_READ_WINDOW_BYTES = 64 * 1024**2


@dataclass(frozen=True, slots=True)
class _ShardExportTask:
    """Offsets and selected traces for one spatial shard; fully live shards need no bit mask."""

    shard_spatial: tuple[int, ...]
    spatial_slices: tuple[slice, ...]
    shard_row_start: NDArray[np.int64]
    live_traces: int
    packed_mask: bytes | None

    def unpack_mask(self) -> NDArray[np.bool_]:
        """Recover the edge-clipped mask, discarding any padding bits in the last byte."""
        shape = tuple(s.stop - s.start for s in self.spatial_slices)
        if self.packed_mask is None:
            return np.ones(shape, dtype=bool)
        bits = np.frombuffer(self.packed_mask, dtype=np.uint8)
        return np.unpackbits(bits, count=math.prod(shape)).view(np.bool_).reshape(shape)


def _window_shape(
    shape: tuple[int, ...],
    shards: tuple[int, ...],
    mask_chunks: tuple[int, ...] | None,
    window_bytes: int,
) -> tuple[int, ...]:
    """Keep windows contiguous in C order and avoid splitting spatial shards."""
    for axis, unit in enumerate(shards):
        tail = math.prod(shape[axis + 1 :])
        capacity = window_bytes // max(1, tail)
        if capacity < unit and unit == 1 and axis < len(shape) - 1:
            continue
        step = min(shape[axis], max(1, capacity // unit) * unit)
        if mask_chunks is not None and step < shape[axis]:
            alignment = math.lcm(unit, mask_chunks[axis])
            if 0 < alignment <= step:
                step = (step // alignment) * alignment
        window = (1,) * axis + (step, *shape[axis + 1 :])
        if step * tail > window_bytes:
            logger.warning(
                "Shard-aligned trace mask window %s requires %d bytes, exceeding the %d-byte target "
                "(spatial shards %s). Export planning may use additional memory.",
                window,
                step * tail,
                window_bytes,
                shards,
            )
        return window
    raise AssertionError  # pragma: no cover


@dataclass(frozen=True, slots=True)
class _ShardTaskPlanner:
    """Stream independently verifiable shard tasks in C order."""

    trace_mask: zarr_Array[Any] | NDArray[np.bool_]
    selection_mask: NDArray[np.bool_] | DaskArray | zarr_Array[Any] | None
    shards: tuple[int, ...]
    window_bytes: int = _MASK_READ_WINDOW_BYTES

    def __iter__(self) -> Iterator[_ShardExportTask]:
        shape = tuple(int(s) for s in self.trace_mask.shape)
        selection = self.selection_mask
        if selection is not None and shape != selection.shape:
            msg = "Selection mask and trace mask shapes do not match."
            raise ValueError(msg)
        if not all(shape):
            return
        if isinstance(selection, DaskArray):
            # Evaluate arbitrary lazy Dask selections once on local threads so chunks spanning
            # multiple planning windows are never re-evaluated or sent to an ambient client.
            selection = np.asarray(selection.compute(scheduler="threads"), dtype=np.bool_)  # type: ignore[no-untyped-call]

        chunks = getattr(self.trace_mask, "chunks", None)
        window_shape = _window_shape(shape, self.shards, chunks, self.window_bytes)
        offset = 0
        for window in ChunkIterator(shape, window_shape).iter_slices():
            live = np.asarray(self.trace_mask[window], dtype=bool)
            if selection is not None:
                live = live & np.asarray(selection[window], dtype=bool)
            if live.any():
                for task in self._window_tasks(live, window, offset):
                    offset += task.live_traces
                    yield task
            del live  # Release this window before reading the next one.

    def _window_tasks(
        self, live: NDArray[np.bool_], window: tuple[slice, ...], offset: int
    ) -> Iterator[_ShardExportTask]:
        """Assign each shard the exclusive C-order prefix of live traces in each of its rows."""
        counts = np.asarray(live.sum(axis=-1, dtype=np.int64))
        row_start = np.cumsum(counts).reshape(counts.shape)
        row_start -= counts
        row_start += offset
        del counts
        for block in ChunkIterator(live.shape, self.shards).iter_slices():
            mask = live[block]
            if not mask.any():
                continue
            region = tuple(slice(w.start + b.start, w.start + b.stop) for w, b in zip(window, block, strict=True))
            outer = block[:-1]
            row_counts = mask.sum(axis=-1, dtype=np.int64)
            live_traces = int(row_counts.sum())
            yield _ShardExportTask(
                shard_spatial=tuple(s.start // n for s, n in zip(region, self.shards, strict=True)),
                spatial_slices=region,
                shard_row_start=np.array(row_start[outer], copy=True),
                live_traces=live_traces,
                packed_mask=None if live_traces == mask.size else np.packbits(mask).tobytes(),
            )
            row_start[outer] += row_counts
