"""Plan C-order SEG-Y offsets and column masks without materializing the whole grid."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from mdio.core.indexing import ChunkIterator

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray
    from zarr import Array as zarr_Array

logger = logging.getLogger(__name__)
_MASK_READ_WINDOW_BYTES = 64 * 1024**2


@dataclass(frozen=True, slots=True)
class _ExportTask:
    """Offsets and selected traces for one spatial column of chunks or shards."""

    spatial_index: tuple[int, ...]
    spatial_slices: tuple[slice, ...]
    row_start: NDArray[np.int64]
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
    spatial_block: tuple[int, ...],
    mask_chunks: tuple[int, ...] | None,
    window_bytes: int,
    *,
    warn: bool = True,
) -> tuple[int, ...]:
    """Keep windows contiguous in C order and avoid splitting storage objects."""
    for axis, unit in enumerate(spatial_block):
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
        if warn and step * tail > window_bytes:
            logger.warning(
                "Block-aligned trace mask window %s requires %d bytes, exceeding the %d-byte target "
                "(spatial block %s). Export planning may use additional memory.",
                window,
                step * tail,
                window_bytes,
                spatial_block,
            )
        return window
    raise AssertionError  # pragma: no cover


def _read_mask_window(
    trace_mask: zarr_Array[Any] | NDArray[np.bool_],
    window: tuple[slice, ...],
    chunks: tuple[int, ...] | None,
    window_bytes: int,
) -> NDArray[np.bool_]:
    """Read one mask window, reading chunks sequentially if concurrent decode would exceed ``window_bytes``."""
    if chunks is None:
        return np.asarray(trace_mask[window], dtype=bool)
    # Zarr decodes full padded chunks even when chunk dimensions exceed array shape.
    chunk_bytes = math.prod(chunks)
    overlapped = math.prod(((w.stop - 1) // c) - (w.start // c) + 1 for w, c in zip(window, chunks, strict=True))
    if overlapped <= 1 or overlapped * chunk_bytes <= window_bytes:
        return np.asarray(trace_mask[window], dtype=bool)

    out = np.empty(tuple(w.stop - w.start for w in window), dtype=bool)
    base = tuple((w.start // c) * c for w, c in zip(window, chunks, strict=True))
    span = tuple(w.stop - b for w, b in zip(window, base, strict=True))
    for rel in ChunkIterator(span, chunks).iter_slices():
        src = tuple(
            slice(max(w.start, b + r.start), min(w.stop, b + r.stop)) for w, b, r in zip(window, base, rel, strict=True)
        )
        dst = tuple(slice(s.start - w.start, s.stop - w.start) for s, w in zip(src, window, strict=True))
        out[dst] = trace_mask[src]
    return out


def _sub_window(
    window: tuple[slice, ...],
    live: NDArray[np.bool_],
    axis: int,
    start: int,
    stop: int,
) -> tuple[tuple[slice, ...], NDArray[np.bool_]]:
    """Slice a C-order mask region along ``axis`` without copying."""
    origin = window[axis].start
    sub = (*window[:axis], slice(origin + start, origin + stop), *window[axis + 1 :])
    indexer = (slice(None),) * axis + (slice(start, stop),)
    return sub, live[indexer]


def _axis_counts(live: NDArray[np.bool_], axis: int) -> NDArray[Any]:
    """Count live entries per slice along ``axis`` without allocating more than half of ``live.nbytes``."""
    length = live.shape[axis]
    # Axes before `axis` all have extent 1, so reshaping to (length, -1) preserves C order.
    flat = live.reshape(length, -1)
    tail = flat.shape[1]
    if tail == 1:
        return flat[:, 0]
    return np.asarray(flat.sum(axis=1, dtype=np.min_scalar_type(tail)))


def _split_aligned_slabs(  # noqa: PLR0913
    window: tuple[slice, ...],
    live: NDArray[np.bool_],
    by_row: NDArray[Any],
    axis: int,
    inner: tuple[int, ...],
    goal: int,
    maximum: int,
) -> Iterator[tuple[tuple[slice, ...], NDArray[np.bool_], int]]:
    """Group consecutive inner-chunk-aligned slabs along ``axis`` up to ``goal``."""
    origin = window[axis].start
    unit = inner[axis]
    length = live.shape[axis]
    first_cut = unit - (origin % unit)
    acc_start: int | None = None
    acc_stop = 0
    acc_count = 0
    b0 = 0
    b1 = min(first_cut, length)
    while b0 < length:
        slab_count = (
            int(np.count_nonzero(by_row[b0:b1])) if by_row.dtype == np.bool_ else int(by_row[b0:b1].sum(dtype=np.int64))
        )
        if slab_count > goal:
            if acc_start is not None:
                yield (*_sub_window(window, live, axis, acc_start, acc_stop), acc_count)
                acc_start = None
                acc_count = 0
            sub, sub_live = _sub_window(window, live, axis, b0, b1)
            yield from _split_piece(sub, sub_live, inner, goal, maximum)
        elif slab_count > 0:
            if acc_start is not None and acc_count + slab_count > goal:
                yield (*_sub_window(window, live, axis, acc_start, acc_stop), acc_count)
                acc_start = None
                acc_count = 0
            if acc_start is None:
                acc_start = b0
            acc_stop = b1
            acc_count += slab_count
        b0 = b1
        b1 = min(b0 + unit, length)
    if acc_start is not None:
        yield (*_sub_window(window, live, axis, acc_start, acc_stop), acc_count)


def _split_oversized_slab(  # noqa: PLR0913
    window: tuple[slice, ...],
    live: NDArray[np.bool_],
    by_row: NDArray[Any],
    axis: int,
    inner: tuple[int, ...],
    goal: int,
    maximum: int,
    count: int,
) -> Iterator[tuple[tuple[slice, ...], NDArray[np.bool_], int]]:
    """Split a single oversized inner-chunk slab into balanced pieces along ``axis``."""
    length = live.shape[axis]
    rem_live = count
    pos = 0
    while pos < length:
        row_live = int(by_row[pos])
        if row_live == 0:
            pos += 1
            continue
        if row_live > maximum:
            sub, sub_live = _sub_window(window, live, axis, pos, pos + 1)
            yield from _split_piece(sub, sub_live, inner, goal, maximum)
            rem_live -= row_live
            pos += 1
            continue
        rem_pieces = max(1, math.ceil(rem_live / maximum))
        balanced_cap = math.ceil(rem_live / rem_pieces)
        end = pos
        acc = 0
        while end < length:
            nxt = int(by_row[end])
            if acc + nxt > maximum:
                break
            if acc >= balanced_cap and (rem_live - acc) <= maximum * (rem_pieces - 1):
                break
            acc += nxt
            end += 1
        yield (*_sub_window(window, live, axis, pos, end), acc)
        rem_live -= acc
        pos = end


def _split_piece(
    window: tuple[slice, ...],
    live: NDArray[np.bool_],
    inner: tuple[int, ...],
    goal: int,
    maximum: int,
) -> Iterator[tuple[tuple[slice, ...], NDArray[np.bool_], int]]:
    """Partition a C-order mask region into windows of at most ``maximum`` live traces.

    Preserves inner-chunk boundaries whenever a single slab fits in ``maximum`` so chunks
    are read once, groups small slabs up to ``goal``, and falls back to balanced splits
    only when an individual inner-chunk slab exceeds ``maximum``.
    """
    count = int(np.count_nonzero(live))
    if count == 0:
        return
    if count <= goal:
        yield window, live, count
        return

    axis = next((i for i, size in enumerate(live.shape) if size > 1), None)
    if axis is None:
        yield window, live, count
        return

    length = live.shape[axis]
    origin = window[axis].start
    unit = inner[axis]
    spans_multiple_slabs = (origin + length - 1) // unit > origin // unit
    if count <= maximum and not spans_multiple_slabs:
        yield window, live, count
        return

    by_row = _axis_counts(live, axis)
    if spans_multiple_slabs:
        yield from _split_aligned_slabs(window, live, by_row, axis, inner, goal, maximum)
    else:
        yield from _split_oversized_slab(window, live, by_row, axis, inner, goal, maximum, count)


@dataclass(frozen=True, slots=True)
class _ExportTaskPlanner:
    """Stream spatial column tasks in C order."""

    trace_mask: zarr_Array[Any] | NDArray[np.bool_]
    selection_mask: NDArray[np.bool_] | None
    spatial_block: tuple[int, ...]
    inner_block: tuple[int, ...] | None = None
    window_bytes: int = _MASK_READ_WINDOW_BYTES

    def __iter__(self) -> Iterator[_ExportTask]:
        offset = 0
        for window, live in self._live_windows():
            for task in self._window_tasks(live, window, offset):
                offset += task.live_traces
                yield task
            del live

    def _live_windows(
        self, *, block: tuple[int, ...] | None = None
    ) -> Iterator[tuple[tuple[slice, ...], NDArray[np.bool_]]]:
        shape = tuple(int(s) for s in self.trace_mask.shape)
        selection = self.selection_mask
        if selection is not None and shape != selection.shape:
            msg = "Selection mask and trace mask shapes do not match."
            raise ValueError(msg)
        if not all(shape):
            return

        unit = self.spatial_block if block is None else block
        chunks = getattr(self.trace_mask, "chunks", None)
        window_shape = _window_shape(shape, unit, chunks, self.window_bytes)
        for window in ChunkIterator(shape, window_shape).iter_slices():
            live = _read_mask_window(self.trace_mask, window, chunks, self.window_bytes)
            if selection is not None:
                live = live & np.asarray(selection[window], dtype=bool)
            if live.any():
                yield window, live
            del live  # Release this window before reading the next one.

    def max_task_cursor_bytes(self) -> int:
        """Maximum ``int64`` row-cursor bytes held by one ``_ExportTask``."""
        shape = tuple(int(s) for s in self.trace_mask.shape)
        if len(shape) <= 1 or not all(shape):
            return 8
        return 8 * math.prod(min(b, s) for b, s in zip(self.spatial_block[:-1], shape[:-1], strict=True))

    def planning_memory_bytes(self) -> int:
        """Estimate peak mask-tile, decoded-chunk, pending-group, and row-cursor bytes."""
        shape = tuple(int(s) for s in self.trace_mask.shape)
        if not shape or not all(shape):
            return 0
        inner = self.inner_block or self.spatial_block
        chunks = getattr(self.trace_mask, "chunks", None)
        tile_shape = _window_shape(shape, inner, chunks, self.window_bytes, warn=False)
        tile_bytes = math.prod(tile_shape)
        # Applying selection_mask allocates a combined tile alongside the read tile.
        mask_bytes = tile_bytes * (2 if self.selection_mask is not None else 1)
        # _read_mask_window reads sequentially whenever concurrent chunk decodes would exceed window_bytes.
        if chunks is None:
            decode_bytes = 0
        else:
            # Zarr decodes full padded chunks even when chunk dimensions exceed array shape.
            chunk_bytes = math.prod(chunks)
            total_chunks = math.prod(math.ceil(s / c) for s, c in zip(shape, chunks, strict=True))
            max_concurrent_chunks = min(total_chunks, max(1, self.window_bytes // chunk_bytes))
            decode_bytes = max_concurrent_chunks * chunk_bytes
        # output_windows emits pieces > window_bytes immediately, so pending never exceeds window_bytes.
        pending_bytes = min(self.window_bytes, tile_bytes)
        # _stripe_tasks holds row_start plus the yielded task's copied starts simultaneously.
        tile_cursor_bytes = 8 * math.prod(tile_shape[:-1]) if len(tile_shape) > 1 else 8
        cursor_bytes = max(min(self.window_bytes, tile_cursor_bytes), 2 * self.max_task_cursor_bytes())
        return mask_bytes + decode_bytes + pending_bytes + cursor_bytes

    def count_live_traces(self) -> int:
        """Count selected traces using bounded mask-only tiles independent of sample shard geometry."""
        unit = (1,) * len(self.trace_mask.shape)
        return sum(int(np.count_nonzero(mask)) for _, mask in self._live_windows(block=unit))

    def output_windows(
        self,
        max_traces: int,
        *,
        target_traces: int | None = None,
    ) -> Iterator[tuple[int, Iterator[_ExportTask]]]:
        """Yield contiguous, independently addressable output buffers and their column tasks."""
        if max_traces < 1:
            msg = f"max_traces must be positive, got {max_traces}."
            raise ValueError(msg)
        goal = max_traces if target_traces is None else max(1, min(target_traces, max_traces))
        inner = self.inner_block or self.spatial_block

        def collect(group: list[tuple[tuple[slice, ...], NDArray[np.bool_], int]]) -> Iterator[_ExportTask]:
            offset = 0
            while group:
                win, mask, cnt = group.pop(0)
                yield from self._window_tasks(mask, win, offset)
                offset += cnt

        pending: list[tuple[tuple[slice, ...], NDArray[np.bool_], int]] = []
        used = 0
        mask_bytes = 0
        for window, live in self._live_windows(block=inner):
            for piece_win, piece_live, piece_count in _split_piece(window, live, inner, goal, max_traces):
                if pending and (used + piece_count > goal or mask_bytes + piece_live.nbytes > self.window_bytes):
                    yield used, collect(pending)
                    pending = []
                    used = 0
                    mask_bytes = 0
                if piece_count >= goal or piece_live.nbytes > self.window_bytes:
                    yield piece_count, collect([(piece_win, piece_live, piece_count)])
                else:
                    # Detach small slices from a larger mask tile so the tile can be freed promptly.
                    owned = piece_live.copy() if piece_live.base is not None else piece_live
                    pending.append((piece_win, owned, piece_count))
                    used += piece_count
                    mask_bytes += owned.nbytes
                    del owned
                del piece_live
            del live
        if pending:
            yield used, collect(pending)

    def _window_tasks(self, live: NDArray[np.bool_], window: tuple[slice, ...], offset: int) -> Iterator[_ExportTask]:
        """Assign each column the exclusive C-order prefix of live traces in each of its rows."""
        padding = tuple(s.start % n for s, n in zip(window, self.spatial_block, strict=True))
        yield from self._iter_block_tasks(live, window, padding, np.array(offset, dtype=np.int64), axis=0)

    def _iter_block_tasks(  # noqa: PLR0913
        self,
        live: NDArray[np.bool_],
        window: tuple[slice, ...],
        padding: tuple[int, ...],
        base_offsets: NDArray[np.int64],
        axis: int,
    ) -> Iterator[_ExportTask]:
        """Recursively slice outer axes on ``spatial_block`` boundaries so row cursors stay within ``window_bytes``."""
        if (
            axis >= live.ndim - 1
            or 8 * math.prod(live.shape[:-1]) <= self.window_bytes
            or all(self.spatial_block[a] >= live.shape[a] + padding[a] for a in range(axis, live.ndim - 1))
        ):
            yield from self._stripe_tasks(live, window, padding, base_offsets)
            return

        step = self.spatial_block[axis]
        pad_axis = padding[axis]
        padded_len = live.shape[axis] + pad_axis
        if step >= padded_len:
            next_base = self._promote_base_offsets(live, base_offsets, axis)
            yield from self._iter_block_tasks(live, window, padding, next_base, axis + 1)
            return

        origin = window[axis].start
        cur_base = base_offsets.copy()
        for start in range(0, padded_len, step):
            stop = min(start + step, padded_len)
            c0 = max(0, start - pad_axis)
            c1 = stop - pad_axis
            sub = live[(slice(None),) * axis + (slice(c0, c1),)]
            if not sub.any():
                continue
            sub_window = (*window[:axis], slice(origin + c0, origin + c1), *window[axis + 1 :])
            sub_pad = (*padding[:axis], (origin + c0) % step, *padding[axis + 1 :])
            if 8 * math.prod(sub.shape[:-1]) <= self.window_bytes:
                yield from self._stripe_tasks(sub, sub_window, sub_pad, cur_base)
            else:
                next_base = self._promote_base_offsets(sub, cur_base, axis)
                yield from self._iter_block_tasks(sub, sub_window, sub_pad, next_base, axis + 1)
            cur_base += sub.reshape(cur_base.size, -1).sum(axis=1, dtype=np.int64).reshape(cur_base.shape)

    @staticmethod
    def _promote_base_offsets(
        live: NDArray[np.bool_],
        base_offsets: NDArray[np.int64],
        axis: int,
    ) -> NDArray[np.int64]:
        """Compute exact C-order starting offsets for each slice along ``axis`` under each outer prefix."""
        totals = live.reshape(base_offsets.size, live.shape[axis], -1).sum(axis=2, dtype=np.int64)
        promoted = np.cumsum(totals, axis=1, dtype=np.int64)
        promoted -= totals
        promoted += base_offsets.reshape(-1, 1)
        return promoted.reshape(live.shape[: axis + 1])

    def _stripe_tasks(
        self,
        live: NDArray[np.bool_],
        window: tuple[slice, ...],
        padding: tuple[int, ...],
        base_offsets: NDArray[np.int64],
    ) -> Iterator[_ExportTask]:
        aligned = not any(padding)
        if live.ndim == 1:
            row_start = base_offsets.copy()
        else:
            counts = (
                live[..., 0] if live.shape[-1] == 1 else live.sum(axis=-1, dtype=np.min_scalar_type(live.shape[-1]))
            )
            counts_2d = counts.reshape(base_offsets.size, -1)
            row_start = np.empty(counts_2d.shape, dtype=np.int64)
            np.cumsum(counts_2d, axis=1, dtype=np.int64, out=row_start)
            row_start -= counts_2d
            row_start += base_offsets.reshape(-1, 1)
            row_start = row_start.reshape(counts.shape)
            del counts
        shape = tuple(n + p for n, p in zip(live.shape, padding, strict=True))
        for block in ChunkIterator(shape, self.spatial_block).iter_slices():
            # Cloud windows can start inside an object. Clip the selection first, then pad
            # only this task's mask and cursors to the origin expected by the decoder.
            clipped = (
                block
                if aligned
                else tuple(slice(max(0, b.start - p), b.stop - p) for b, p in zip(block, padding, strict=True))
            )
            mask = live[clipped]
            if not mask.any():
                continue
            region = tuple(
                slice(w.start + b.start - p, w.start + b.stop - p)
                for w, b, p in zip(window, block, padding, strict=True)
            )
            outer = clipped[:-1]
            row_counts = (
                mask[..., 0]
                if mask.ndim > 1 and mask.shape[-1] == 1
                else mask.sum(axis=-1, dtype=np.min_scalar_type(mask.shape[-1]))
            )
            live_traces = (
                int(np.count_nonzero(row_counts))
                if row_counts.dtype == np.bool_
                else int(row_counts.sum(dtype=np.int64))
            )
            starts = np.array(row_start[outer], copy=True)
            if not aligned:
                pad = [(max(0, p - b.start), 0) for b, p in zip(block, padding, strict=True)]
                mask = np.pad(mask, pad)
                if starts.ndim:
                    starts = np.pad(starts, pad[:-1])
            yield _ExportTask(
                spatial_index=tuple(s.start // n for s, n in zip(region, self.spatial_block, strict=True)),
                spatial_slices=region,
                row_start=starts,
                live_traces=live_traces,
                packed_mask=None if live_traces == mask.size else np.packbits(mask).tobytes(),
            )
            row_start[outer] += row_counts
