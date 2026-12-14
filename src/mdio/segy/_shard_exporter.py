"""Direct streaming Zarr v3 sharded export to local SEG-Y via ``obstore`` and ``os.pwrite``.

Mirrors the direct streaming ingestion path in :mod:`mdio.segy._shard_writer`:

- Opens the Zarr v3 sharded data array via :class:`~mdio.segy._shard_writer.ShardLayout` and
  reads trailing shard indices and coalesced inner-chunk byte ranges concurrently through Rust
  ``obstore`` (S3, GCS, Azure, local, memory).
- Streams one inner-chunk spatial block at a time with 1-block async prefetch pipelining, keeping
  worker RSS flat (~300–500 MiB/worker) instead of materializing full shard columns in Dask.
- Pre-computes exact C-order trace offsets from ``trace_mask`` and writes serialized SEG-Y trace
  bytes directly to their final offsets in ``output_path`` via ``os.pwrite``, eliminating temporary
  block files and the serial ``concat_files`` merge pass.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import multiprocessing as mp
import os
import pickle
import secrets
import struct
import threading
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numcodecs.blosc
import numpy as np
import zarr
from psutil import virtual_memory
from tqdm.auto import tqdm
from zarr import open_group as zarr_open_group
from zarr.codecs import BloscCodec

from mdio.api.io import _normalize_storage_options
from mdio.core.config import MDIOSettings
from mdio.core.utils_write import get_constrained_chunksize
from mdio.exceptions import MDIOMissingVariableError
from mdio.segy._obstore import get_obstore_loop
from mdio.segy._obstore import obstore
from mdio.segy._obstore import require_obstore
from mdio.segy._pool import TRACE_HEADER_BYTES
from mdio.segy._pool import WORKER_BASE_BYTES
from mdio.segy._pool import blosc_threads_per_worker
from mdio.segy._pool import configure_worker_threading
from mdio.segy._pool import iter_spawn_pool
from mdio.segy._pool import memory_bounded_worker_count
from mdio.segy._shard_writer import _EMPTY_CHUNK_SENTINEL
from mdio.segy._shard_writer import ShardLayout
from mdio.segy.creation import _ensure_exportable_text_header
from mdio.segy.creation import _prepare_export_revision
from mdio.segy.creation import make_segy_factory
from mdio.segy.creation import validate_local_output_path
from mdio.segy.utilities import project_headers_array

# Guard private Zarr v3 internals so an incompatible future Zarr release falls back cleanly
# without breaking module import.
try:
    from zarr.core.buffer import default_buffer_prototype

    _ZARR_INTERNALS_AVAILABLE = True
except ImportError:
    _ZARR_INTERNALS_AVAILABLE = False

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from segy.factory import SegyFactory
    from segy.schema import SegySpec
    from upath import UPath
    from zarr import Array as zarr_Array
    from zarr import Group as zarr_Group

logger = logging.getLogger(__name__)

_EMPTY_SENTINEL_U64 = int(_EMPTY_CHUNK_SENTINEL)
_UNSUPPORTED_CF_ATTR_KEYS = ("scale_factor", "add_offset", "missing_value")
_BASE64_F32_BYTES = 4
_BASE64_F64_BYTES = 8
# Fetch headers per live inner block instead of the full shard bounding box when live block fill
# density falls below 50%, avoiding read amplification on sparse selection masks.
_SPARSE_HEADER_BBOX_RATIO = 0.5
_MASK_READ_WINDOW_BYTES = 64 * 1024**2
_LIVE_MASK_CHUNK_BYTES = 10 * 1024**2


def _is_nan_fill_value(value: object) -> bool:
    """Return True if a Zarr ``_FillValue`` attribute represents ``None`` or IEEE NaN."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, str):
        if value.lower() in ("nan", "+nan", "-nan"):
            return True
        try:
            raw = base64.b64decode(value, validate=True)
        except (ValueError, TypeError):
            return False
        if len(raw) in (_BASE64_F32_BYTES, _BASE64_F64_BYTES):
            fmt = "<f" if len(raw) == _BASE64_F32_BYTES else "<d"
            return math.isnan(struct.unpack(fmt, raw)[0])
    return False


def _has_unsupported_cf_coding(data_array: zarr_Array) -> bool:
    """Return True if xarray ``mask_and_scale`` would transform values from raw Zarr chunks."""
    attrs = data_array.attrs
    if any(k in attrs for k in _UNSUPPORTED_CF_ATTR_KEYS):
        return True
    if "_FillValue" in attrs:
        # Floating-point arrays with NaN/_FillValue=None are a no-op under xarray CFMaskCoder.
        return not (np.issubdtype(data_array.dtype, np.floating) and _is_nan_fill_value(attrs["_FillValue"]))
    return False


@dataclass(frozen=True, slots=True)
class _ExportPlan:
    """Resolved worker concurrency and Blosc threading for one sharded export."""

    num_tasks: int
    num_workers: int
    blosc_threads: int


@dataclass(frozen=True, slots=True)
class _ShardExportTask:
    """Compact per-shard-column payload dispatched to an export worker process."""

    shard_spatial: tuple[int, ...]
    spatial_slices: tuple[slice, ...]
    shard_row_start: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _ExportWorkerState:
    """Per-process handles initialized once by :func:`_export_worker_init`."""

    data_array: zarr_Array
    header_array: zarr_Array
    live_mask: zarr_Array
    layout: ShardLayout
    segy_spec: SegySpec
    binary_header: dict[str, int]
    segy_factory: SegyFactory
    output_path: str
    base_offset: int
    trace_byte_size: int
    n_samples: int
    n_time_shards: int


_worker_state: _ExportWorkerState | None = None


def _export_worker_bytes(
    layout: ShardLayout,
    n_samples: int,
    *,
    spatial_shape: tuple[int, ...] | None = None,
    trace_byte_size: int | None = None,
) -> int:
    """Estimate peak resident bytes of one streaming sharded export worker."""
    raw_trace_bytes = n_samples * layout.dtype.itemsize + TRACE_HEADER_BYTES
    trace_bytes = max(raw_trace_bytes, trace_byte_size) if trace_byte_size is not None else raw_trace_bytes
    if spatial_shape is not None:
        eff_shard = tuple(min(s, n) for s, n in zip(layout.shard_shape[:-1], spatial_shape, strict=True))
        eff_chunk = tuple(min(c, n) for c, n in zip(layout.chunk_shape[:-1], spatial_shape, strict=True))
    else:
        eff_shard = layout.shard_shape[:-1]
        eff_chunk = layout.chunk_shape[:-1]
    shard_traces = int(np.prod(eff_shard, dtype=np.int64))
    block_traces = int(np.prod(eff_chunk, dtype=np.int64))
    header_region_bytes = 2 * shard_traces * TRACE_HEADER_BYTES
    # Double-buffered inner spatial block (current decode + prefetched ranges + SEG-Y serialization).
    block_pipeline_bytes = 3 * block_traces * trace_bytes
    return WORKER_BASE_BYTES + header_region_bytes + block_pipeline_bytes


def _plan_export(  # noqa: PLR0913
    layout: ShardLayout,
    n_samples: int,
    num_tasks: int,
    export_cpus: int,
    *,
    spatial_shape: tuple[int, ...] | None = None,
    trace_byte_size: int | None = None,
) -> _ExportPlan:
    """Compute RAM-bounded worker process count and Blosc thread budget."""
    requested_workers = max(1, min(num_tasks, export_cpus))
    worker_bytes = _export_worker_bytes(
        layout,
        n_samples,
        spatial_shape=spatial_shape,
        trace_byte_size=trace_byte_size,
    )
    num_workers = memory_bounded_worker_count(
        requested_workers,
        worker_bytes,
        memory=virtual_memory(),
        label="sharded export",
    )
    blosc_threads = blosc_threads_per_worker(export_cpus, num_workers)
    return _ExportPlan(num_tasks=num_tasks, num_workers=num_workers, blosc_threads=blosc_threads)


def _pwrite_all(fd: int, data: bytes | bytearray | memoryview, offset: int) -> None:
    """Write every byte of ``data`` at ``offset`` via ``os.pwrite``, handling short writes."""
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            msg = f"os.pwrite wrote {n} bytes at offset {offset + written}."
            raise OSError(msg)
        written += n


async def _fetch_shard_index_async(
    layout: ShardLayout,
    path: str,
) -> NDArray[np.uint64] | None:
    """Fetch and decode one shard's trailing offset/length index, or ``None`` if absent."""
    try:
        resp = await obstore.get_async(
            layout.object_store,
            path,
            options={"range": {"suffix": layout.expected_index_size}},
        )
        raw = (await resp.bytes_async()).to_bytes()
    except (FileNotFoundError, obstore.exceptions.NotFoundError):
        return None
    buf = default_buffer_prototype().buffer.from_bytes(raw)
    index_nd = layout.index_transform.decode_chunk(buf, layout.index_spec)
    return index_nd.as_numpy_array()


async def _fetch_column_indices_async(
    layout: ShardLayout,
    shard_paths: list[str],
) -> list[NDArray[np.uint64] | None]:
    """Fetch all time-shard trailing indices for one spatial shard column concurrently."""
    return list(await asyncio.gather(*(_fetch_shard_index_async(layout, p) for p in shard_paths)))


async def _fetch_single_shard_block_async(
    layout: ShardLayout,
    path: str,
    depth_indices: list[int],
    starts: list[int],
    ends: list[int],
) -> tuple[list[int], list[bytes]]:
    """Fetch coalesced byte ranges for one inner spatial block inside a single time shard."""
    parts = await obstore.get_ranges_async(layout.object_store, path, starts=starts, ends=ends)
    return depth_indices, [bytes(part) for part in parts]


async def _fetch_block_ranges_async(
    layout: ShardLayout,
    shard_paths: list[str],
    indices: list[NDArray[np.uint64] | None],
    local_spatial: tuple[int, ...],
    n_samples: int,
) -> list[tuple[int, list[int], list[bytes]]]:
    """Concurrently fetch all non-empty depth inner chunks for one spatial block across time shards."""
    chunk_depth = layout.chunk_shape[-1]
    shard_depth = layout.shard_shape[-1]
    depth_per_shard = layout.chunks_per_shard[-1]

    shard_ids: list[int] = []
    coros = []
    for shard_idx, index_table in enumerate(indices):
        if index_table is None:
            continue
        entries = index_table[local_spatial]
        depth_indices: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        for depth_idx in range(depth_per_shard):
            if shard_idx * shard_depth + depth_idx * chunk_depth >= n_samples:
                break
            off = int(entries[depth_idx, 0])
            length = int(entries[depth_idx, 1])
            if off != _EMPTY_SENTINEL_U64 and length > 0:
                depth_indices.append(depth_idx)
                starts.append(off)
                ends.append(off + length)
        if depth_indices:
            shard_ids.append(shard_idx)
            coros.append(
                _fetch_single_shard_block_async(
                    layout,
                    shard_paths[shard_idx],
                    depth_indices,
                    starts,
                    ends,
                )
            )

    if not coros:
        return []
    fetched = await asyncio.gather(*coros)
    return [
        (shard_idx, depth_indices, raw_chunks)
        for shard_idx, (depth_indices, raw_chunks) in zip(shard_ids, fetched, strict=True)
    ]


def _export_worker_init(  # noqa: PLR0913
    input_path: str,
    storage_options: dict[str, Any] | None,
    data_variable_name: str,
    live_mask: zarr_Array,
    segy_spec: SegySpec,
    binary_header: dict[str, int],
    output_path: str,
    base_offset: int,
    trace_byte_size: int,
    blosc_threads: int,
) -> None:
    """Initialize per-process Zarr, ``obstore``, and ``SegyFactory`` handles once per worker."""
    global _worker_state  # noqa: PLW0603
    configure_worker_threading(blosc_threads)

    # Sharded stores are exclusively Zarr v3 (never use v2 consolidated metadata).
    zarr_group = zarr_open_group(
        input_path,
        mode="r",
        storage_options=storage_options,
        use_consolidated=False,
    )
    data_array = zarr_group[data_variable_name]
    header_array = zarr_group["headers"]
    layout = ShardLayout.from_array(data_array, read_only=True)
    if layout is None:
        msg = f"Expected sharded Zarr v3 array for {data_variable_name!r} inside export worker."
        raise RuntimeError(msg)

    segy_factory = make_segy_factory(spec=segy_spec, binary_header=binary_header)
    n_samples = int(data_array.shape[-1])
    n_time_shards = -(-n_samples // layout.shard_shape[-1])
    _worker_state = _ExportWorkerState(
        data_array=data_array,
        header_array=header_array,
        live_mask=live_mask,
        layout=layout,
        segy_spec=segy_spec,
        binary_header=binary_header,
        segy_factory=segy_factory,
        output_path=output_path,
        base_offset=base_offset,
        trace_byte_size=trace_byte_size,
        n_samples=n_samples,
        n_time_shards=n_time_shards,
    )


def _decode_and_write_block(  # noqa: PLR0913
    state: _ExportWorkerState,
    fd: int,
    fetched: list[tuple[int, list[int], list[bytes]]],
    block_slices: tuple[slice, ...],
    shard_live_mask: NDArray[np.bool_],
    shard_row_start: NDArray[np.int64],
    block_headers: NDArray[Any],
    segy_factory: SegyFactory,
) -> int:
    """Decode one inner spatial block's chunks and ``os.pwrite`` serialized traces to final offsets."""
    layout = state.layout
    block_live = shard_live_mask[block_slices]
    live_positions = np.nonzero(block_live)
    n_live = int(len(live_positions[0]))
    if n_live == 0:
        return 0

    samples_buf = np.full((n_live, state.n_samples), layout.fill_value, dtype=layout.dtype)
    buf_factory = default_buffer_prototype().buffer.from_bytes
    chunk_depth = layout.chunk_shape[-1]
    shard_depth = layout.shard_shape[-1]

    for shard_idx, depth_indices, raw_chunks in fetched:
        for depth_idx, raw_bytes in zip(depth_indices, raw_chunks, strict=True):
            start = shard_idx * shard_depth + depth_idx * chunk_depth
            width = min(chunk_depth, state.n_samples - start)
            decoded = layout.inner_transform.decode_chunk(buf_factory(raw_bytes), layout.chunk_spec).as_numpy_array()
            samples_buf[:, start : start + width] = decoded[(*live_positions, slice(0, width))]

    block_headers_live = block_headers[live_positions]

    outer_slices = block_slices[:-1]
    c_last = block_slices[-1].start
    preceding_in_shard = np.asarray(shard_live_mask[(*outer_slices, slice(0, c_last))].sum(axis=-1, dtype=np.int64))
    row_counts = np.asarray(block_live.sum(axis=-1, dtype=np.int64))
    outer_starts = tuple(s.start for s in outer_slices)

    cursor = 0
    for outer_local in np.ndindex(block_live.shape[:-1]):
        cnt = int(row_counts[outer_local])
        if cnt == 0:
            continue
        outer_in_shard = tuple(o0 + ol for o0, ol in zip(outer_starts, outer_local, strict=True))
        trace_off = int(shard_row_start[outer_in_shard]) + int(preceding_in_shard[outer_local])
        raw_segy = segy_factory.create_traces(
            block_headers_live[cursor : cursor + cnt],
            samples_buf[cursor : cursor + cnt],
        )
        _pwrite_all(fd, raw_segy, state.base_offset + trace_off * state.trace_byte_size)
        cursor += cnt

    return n_live


def _export_shard_with_state(
    state: _ExportWorkerState,
    task: _ShardExportTask,
    *,
    segy_factory: SegyFactory | None = None,
) -> int:
    """Export one spatial shard column by pipelining ``obstore`` range GETs, decode, and ``pwrite``."""
    active_factory = state.segy_factory if segy_factory is None else segy_factory
    layout = state.layout
    loop = get_obstore_loop()
    prefix = layout.key_prefix
    shard_paths = [
        f"{prefix}/{chunk_key}" if prefix else chunk_key
        for chunk_key in (
            layout.metadata.encode_chunk_key((*task.shard_spatial, t)) for t in range(state.n_time_shards)
        )
    ]

    # Lazily slice this shard's mask from the compressed in-memory live_mask Zarr array.
    shard_live_mask = np.asarray(state.live_mask[task.spatial_slices], dtype=bool)

    # 1. Fetch all time-shard trailing indices concurrently.
    indices = asyncio.run_coroutine_threadsafe(
        _fetch_column_indices_async(layout, shard_paths),
        loop,
    ).result()

    # 2. Identify live inner spatial blocks inside this shard column (C-order).
    chunk_spatial = layout.chunk_shape[:-1]
    region_shape = shard_live_mask.shape
    grid_counts = tuple(-(-r // c) for r, c in zip(region_shape, chunk_spatial, strict=True))
    live_blocks: list[tuple[tuple[int, ...], tuple[slice, ...]]] = []
    for local_spatial in np.ndindex(grid_counts):
        block_slices = tuple(
            slice(idx * c, min((idx + 1) * c, r))
            for idx, c, r in zip(local_spatial, chunk_spatial, region_shape, strict=True)
        )
        if np.any(shard_live_mask[block_slices]):
            live_blocks.append((local_spatial, block_slices))

    if not live_blocks:
        return 0

    # 3. Fetch and project headers once for dense shards; for sparse masks (<50% bbox fill), fetch
    # per live inner block so dead header chunks inside the bounding box are not read needlessly.
    ndim_spatial = len(region_shape)
    hdr_starts = tuple(min(bs[d].start for _, bs in live_blocks) for d in range(ndim_spatial))
    hdr_stops = tuple(max(bs[d].stop for _, bs in live_blocks) for d in range(ndim_spatial))
    bbox_blocks = math.prod(-(-(hdr_stops[d] - hdr_starts[d]) // chunk_spatial[d]) for d in range(ndim_spatial))
    headers_region: NDArray[Any] | None = None
    if len(live_blocks) >= bbox_blocks * _SPARSE_HEADER_BBOX_RATIO:
        hdr_global_slices = tuple(
            slice(task.spatial_slices[d].start + hdr_starts[d], task.spatial_slices[d].start + hdr_stops[d])
            for d in range(ndim_spatial)
        )
        headers_region = project_headers_array(np.asarray(state.header_array[hdr_global_slices]), state.segy_spec)

    # 4. Pipeline range GETs (block i+1) with Blosc decode + SEG-Y serialize + os.pwrite (block i).
    def _submit_fetch(local_spatial: tuple[int, ...]) -> Future[list[tuple[int, list[int], list[bytes]]]]:
        return asyncio.run_coroutine_threadsafe(
            _fetch_block_ranges_async(layout, shard_paths, indices, local_spatial, state.n_samples),
            loop,
        )

    traces_written = 0
    next_fut: Future[list[tuple[int, list[int], list[bytes]]]] | None = None
    fd = os.open(state.output_path, os.O_WRONLY)
    try:
        next_fut = _submit_fetch(live_blocks[0][0])
        for idx, (_local_spatial, block_slices) in enumerate(live_blocks):
            cur_fut = next_fut
            next_fut = None
            fetched = cur_fut.result()
            if idx + 1 < len(live_blocks):
                next_fut = _submit_fetch(live_blocks[idx + 1][0])
            if headers_region is not None:
                hdr_block_slices = tuple(
                    slice(bs.start - h0, bs.stop - h0) for bs, h0 in zip(block_slices, hdr_starts, strict=True)
                )
                block_headers = headers_region[hdr_block_slices]
            else:
                block_global_slices = tuple(
                    slice(
                        task.spatial_slices[d].start + block_slices[d].start,
                        task.spatial_slices[d].start + block_slices[d].stop,
                    )
                    for d in range(ndim_spatial)
                )
                block_headers = project_headers_array(
                    np.asarray(state.header_array[block_global_slices]),
                    state.segy_spec,
                )
            traces_written += _decode_and_write_block(
                state=state,
                fd=fd,
                fetched=fetched,
                block_slices=block_slices,
                shard_live_mask=shard_live_mask,
                shard_row_start=task.shard_row_start,
                block_headers=block_headers,
                segy_factory=active_factory,
            )
    finally:
        if next_fut is not None:
            next_fut.cancel()
        os.close(fd)

    return traces_written


def _export_shard_worker(task: _ShardExportTask) -> int:
    """Process-pool entrypoint delegating to :func:`_export_shard_with_state`."""
    state = _worker_state
    if state is None:
        msg = "Export worker state was not initialized."
        raise RuntimeError(msg)
    return _export_shard_with_state(state, task)


def _compute_read_window(
    spatial_shape: tuple[int, ...],
    shard_spatial_shape: tuple[int, ...],
    mask_chunks: tuple[int, ...] | None,
    window_bytes: int,
) -> tuple[int, int]:
    """Choose the outermost C-ordered ``(read_axis, read_step)`` bounded by ``window_bytes``."""
    split_axis = next((d for d, s in enumerate(shard_spatial_shape) if s > 1), len(spatial_shape) - 1)
    for axis in range(split_axis + 1):
        tail_elems = math.prod(spatial_shape[axis + 1 :])
        unit = shard_spatial_shape[axis]
        max_elems = window_bytes // max(1, tail_elems)
        if max_elems < unit and axis < split_axis:
            continue
        step = min(spatial_shape[axis], max(1, max_elems // unit) * unit)
        if mask_chunks is not None and step < spatial_shape[axis] and mask_chunks[axis] > 0:
            align = math.lcm(unit, mask_chunks[axis])
            if align <= step:
                step = (step // align) * align
        return axis, step
    raise AssertionError  # pragma: no cover


def _emit_window_shard_tasks(
    window_live: NDArray[np.bool_],
    window_starts: tuple[int, ...],
    shard_spatial_shape: tuple[int, ...],
    running_total: int,
    tasks: list[_ShardExportTask],
) -> int:
    """Append non-empty :class:`_ShardExportTask` entries for one C-ordered mask window."""
    window_shape = window_live.shape
    window_shard_starts = tuple(start // s for start, s in zip(window_starts, shard_spatial_shape, strict=True))

    row_totals = np.asarray(window_live.sum(axis=-1, dtype=np.int64))
    row_base = (running_total + np.cumsum(row_totals.ravel(), dtype=np.int64) - row_totals.ravel()).reshape(
        row_totals.shape
    )
    running_total += int(row_totals.sum())

    outer_shard_counts = tuple(-(-dim // s) for dim, s in zip(window_shape[:-1], shard_spatial_shape[:-1], strict=True))
    last_shard_size = shard_spatial_shape[-1]
    n_last_local = -(-window_shape[-1] // last_shard_size)
    running_strip = np.zeros(row_totals.shape, dtype=np.int64)

    for last_local in range(n_last_local):
        j0 = last_local * last_shard_size
        j1 = min(j0 + last_shard_size, window_shape[-1])
        strip_counts = np.asarray(window_live[..., j0:j1].sum(axis=-1, dtype=np.int64))
        strip_start = row_base + running_strip
        last_global_slice = slice(window_starts[-1] + j0, window_starts[-1] + j1)
        last_global_shard = window_shard_starts[-1] + last_local

        for outer_local in np.ndindex(outer_shard_counts):
            outer_local_slices = tuple(
                slice(idx * s, min((idx + 1) * s, dim))
                for idx, s, dim in zip(outer_local, shard_spatial_shape[:-1], window_shape[:-1], strict=True)
            )
            if not np.any(strip_counts[outer_local_slices]):
                continue
            tasks.append(
                _ShardExportTask(
                    shard_spatial=(
                        *(base + rel for base, rel in zip(window_shard_starts[:-1], outer_local, strict=True)),
                        last_global_shard,
                    ),
                    spatial_slices=(
                        *(
                            slice(w0 + loc.start, w0 + loc.stop)
                            for w0, loc in zip(window_starts[:-1], outer_local_slices, strict=True)
                        ),
                        last_global_slice,
                    ),
                    shard_row_start=np.array(strip_start[outer_local_slices], dtype=np.int64, order="C", copy=True),
                )
            )

        running_strip += strip_counts

    return running_total


def _plan_live_mask_and_tasks(
    trace_mask_array: zarr_Array | NDArray[np.bool_],
    selection_mask: NDArray[np.bool_] | zarr_Array | None,
    shard_spatial_shape: tuple[int, ...],
    *,
    window_bytes: int = _MASK_READ_WINDOW_BYTES,
) -> tuple[zarr_Array, list[_ShardExportTask], int]:
    """Stream ``trace_mask`` in bounded N-D windows into compressed Zarr and C-order shard tasks."""
    spatial_shape = tuple(int(s) for s in trace_mask_array.shape)
    if selection_mask is not None and spatial_shape != tuple(int(s) for s in selection_mask.shape):
        msg = "Selection mask and trace mask shapes do not match."
        raise ValueError(msg)

    live_mask_zarr = zarr.create_array(
        shape=spatial_shape,
        chunks=get_constrained_chunksize(shape=spatial_shape, dtype=np.bool_, max_bytes=_LIVE_MASK_CHUNK_BYTES),
        store=None,
        dtype=bool,
        fill_value=False,
        compressors=BloscCodec(cname="zstd"),
        zarr_format=3,
    )

    mask_chunks_raw = getattr(trace_mask_array, "chunks", None)
    mask_chunks = tuple(int(c) for c in mask_chunks_raw) if mask_chunks_raw is not None else None
    ndim = len(spatial_shape)
    read_axis, read_step = _compute_read_window(spatial_shape, shard_spatial_shape, mask_chunks, window_bytes)
    axis_len = spatial_shape[read_axis]

    running_total = 0
    tasks: list[_ShardExportTask] = []
    for prefix_idx in np.ndindex(spatial_shape[:read_axis]):
        prefix_slices = tuple(slice(i, i + 1) for i in prefix_idx)
        for b0 in range(0, axis_len, read_step):
            b1 = min(b0 + read_step, axis_len)
            window_slices = (
                *prefix_slices,
                slice(b0, b1),
                *(slice(0, spatial_shape[d]) for d in range(read_axis + 1, ndim)),
            )
            window_live = np.asarray(trace_mask_array[window_slices], dtype=bool)
            if selection_mask is not None:
                window_live = window_live & np.asarray(selection_mask[window_slices], dtype=bool)
            if not np.any(window_live):
                continue

            live_mask_zarr[window_slices] = window_live
            window_starts = (*prefix_idx, b0, *((0,) * (ndim - read_axis - 1)))
            running_total = _emit_window_shard_tasks(
                window_live,
                window_starts,
                shard_spatial_shape,
                running_total,
                tasks,
            )

    return live_mask_zarr, tasks, running_total


def _build_shard_tasks(
    live_mask: NDArray[np.bool_] | zarr_Array,
    shard_spatial_shape: tuple[int, ...],
    *,
    window_bytes: int = _MASK_READ_WINDOW_BYTES,
) -> list[_ShardExportTask]:
    """Partition ``live_mask`` into non-empty spatial shard tasks with exact C-order trace offsets."""
    return _plan_live_mask_and_tasks(live_mask, None, shard_spatial_shape, window_bytes=window_bytes)[1]


def _can_spawn_workers(plan: _ExportPlan, initargs: tuple[Any, ...]) -> bool:
    """Return True when spawned worker processes are appropriate and safe for this run."""
    if plan.num_workers <= 1:
        return False
    if mp.current_process().daemon:
        logger.debug("Current process is daemonic; running sharded export in-process with threads.")
        return False
    try:
        pickle.dumps(initargs)
    except (pickle.PicklingError, TypeError, AttributeError) as exc:
        logger.warning(
            "Sharded export arguments are not picklable (%s); running in-process with threads.",
            exc,
        )
        return False
    return True


def _run_in_process_tasks(
    state: _ExportWorkerState,
    tasks: list[_ShardExportTask],
    plan: _ExportPlan,
) -> int:
    """Run shard export tasks in-process sequentially (1 worker) or via threads (>1 worker)."""
    multi_threaded = plan.num_workers > 1 and len(tasks) > 1
    prev_use_threads = numcodecs.blosc.use_threads
    prev_nthreads = numcodecs.blosc.get_nthreads()
    target_blosc = 1 if multi_threaded else max(1, plan.blosc_threads)
    numcodecs.blosc.use_threads = target_blosc > 1
    numcodecs.blosc.set_nthreads(target_blosc)

    try:
        traces_written = 0
        if not multi_threaded:
            for task in tqdm(tasks, total=len(tasks), unit="shard", desc="Exporting shards"):
                traces_written += _export_shard_with_state(state, task)
            return traces_written

        # Give each thread its own SegyFactory so create_traces does not share mutable spec state.
        thread_local = threading.local()

        def _run_one(task: _ShardExportTask) -> int:
            factory: SegyFactory | None = getattr(thread_local, "segy_factory", None)
            if factory is None:
                factory = make_segy_factory(
                    spec=state.segy_spec.model_copy(deep=True), binary_header=state.binary_header
                )
                thread_local.segy_factory = factory
            return _export_shard_with_state(state, task, segy_factory=factory)

        executor = ThreadPoolExecutor(max_workers=plan.num_workers)
        try:
            futures = [executor.submit(_run_one, task) for task in tasks]
            for fut in tqdm(as_completed(futures), total=len(tasks), unit="shard", desc="Exporting shards"):
                traces_written += fut.result()
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
        return traces_written
    finally:
        numcodecs.blosc.use_threads = prev_use_threads
        numcodecs.blosc.set_nthreads(prev_nthreads)


def _run_process_tasks(
    plan: _ExportPlan,
    tasks: list[_ShardExportTask],
    initargs: tuple[Any, ...],
) -> int:
    """Run shard export tasks across spawned worker processes, cancelling queued work on error."""
    return sum(
        iter_spawn_pool(
            num_workers=plan.num_workers,
            initializer=_export_worker_init,
            initargs=initargs,
            worker=_export_shard_worker,
            tasks=tasks,
            total=plan.num_tasks,
            unit="shard",
            desc="Exporting shards",
        )
    )


def _run_export_tasks(
    plan: _ExportPlan,
    tasks: list[_ShardExportTask],
    initargs: tuple[Any, ...],
    in_process_state: _ExportWorkerState,
) -> int:
    """Execute export tasks using spawned processes when safe, else in-process threads."""
    if _can_spawn_workers(plan, initargs):
        try:
            return _run_process_tasks(plan, tasks, initargs)
        except RuntimeError as exc:
            if "bootstrapping" not in str(exc) and "freeze_support" not in str(exc):
                raise
            logger.warning(
                "Process spawning unavailable in current script context (%s); "
                "falling back to in-process threads for sharded export.",
                exc,
            )
    return _run_in_process_tasks(in_process_state, tasks, plan)


def _resolve_sharded_store(
    zarr_group: zarr_Group,
) -> tuple[str, zarr_Array, ShardLayout] | None:
    """Validate MDIO Zarr group eligibility and return ``(var_name, data_array, layout)``."""
    attrs = dict(zarr_group.attrs)
    attributes = attrs.get("attributes")
    if not isinstance(attributes, dict) or "defaultVariableName" not in attributes:
        logger.warning(
            "MDIO store lacks 'attributes.defaultVariableName'; falling back to standard fsspec/Dask export."
        )
        return None
    default_variable_name = attributes["defaultVariableName"]
    if default_variable_name not in zarr_group or "headers" not in zarr_group or "trace_mask" not in zarr_group:
        logger.warning(
            "MDIO store is missing required variables (%r, 'headers', or 'trace_mask'); "
            "falling back to standard fsspec/Dask export.",
            default_variable_name,
        )
        return None

    data_array = zarr_group[default_variable_name]
    if data_array.shards is None:
        logger.warning(
            "Experimental 'obstore' export is not yet supported for unsharded arrays "
            "(we are working on this implementation); falling back to standard fsspec/Dask export."
        )
        return None

    if _has_unsupported_cf_coding(data_array):
        logger.warning(
            "Sharded array %r uses CF mask/scale coding unsupported by direct obstore export; "
            "falling back to standard fsspec/Dask export.",
            default_variable_name,
        )
        return None

    if not _ZARR_INTERNALS_AVAILABLE:
        logger.warning("Zarr v3 shard-reading internals unavailable; falling back to standard fsspec/Dask export.")
        return None

    layout = ShardLayout.try_from_array(data_array, read_only=True)
    return None if layout is None else (default_variable_name, data_array, layout)


@dataclass(frozen=True, slots=True)
class _StagedExportContext:
    """Immutable metadata and handles required to stage and execute one sharded SEG-Y export."""

    input_path: str
    storage_options: dict[str, Any] | None
    default_variable_name: str
    data_array: zarr_Array
    header_array: zarr_Array
    live_mask: zarr_Array
    layout: ShardLayout
    segy_spec: SegySpec
    binary_header: dict[str, int]
    factory: SegyFactory
    text_header_bytes: bytes
    binary_header_bytes: bytes
    output_file: Path
    total_live_traces: int


def _open_staged_file(output_file: Path) -> tuple[Path, int]:
    """Atomically create a sibling staging file honoring the process umask without ``os.umask``."""
    candidate = output_file.parent / f".{output_file.name}.{secrets.token_hex(8)}.tmp"
    return candidate, os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)


def _stage_and_run_export(ctx: _StagedExportContext, tasks: list[_ShardExportTask]) -> None:
    """Stage an output file atomically via a sibling temp file, execute export tasks, and commit."""
    base_offset = len(ctx.text_header_bytes) + len(ctx.binary_header_bytes)
    trace_byte_size = int(ctx.factory.spec.trace.itemsize)
    total_output_bytes = base_offset + ctx.total_live_traces * trace_byte_size

    settings = MDIOSettings()
    n_samples = int(ctx.data_array.shape[-1])
    plan = _plan_export(
        ctx.layout,
        n_samples,
        len(tasks),
        settings.export_cpus,
        spatial_shape=tuple(int(s) for s in ctx.data_array.shape[:-1]),
        trace_byte_size=trace_byte_size,
    )

    tmp_output: Path | None = None
    try:
        staged_path, staged_fd = _open_staged_file(ctx.output_file)
        tmp_output = staged_path
        with os.fdopen(staged_fd, "wb") as fp:
            fp.write(ctx.text_header_bytes)
            fp.write(ctx.binary_header_bytes)
            fp.truncate(total_output_bytes)

        tmp_output_str = os.fspath(tmp_output)
        initargs = (
            ctx.input_path,
            ctx.storage_options,
            ctx.default_variable_name,
            ctx.live_mask,
            ctx.segy_spec,
            ctx.binary_header,
            tmp_output_str,
            base_offset,
            trace_byte_size,
            plan.blosc_threads,
        )
        in_process_state = _ExportWorkerState(
            data_array=ctx.data_array,
            header_array=ctx.header_array,
            live_mask=ctx.live_mask,
            layout=ctx.layout,
            segy_spec=ctx.segy_spec,
            binary_header=ctx.binary_header,
            segy_factory=ctx.factory,
            output_path=tmp_output_str,
            base_offset=base_offset,
            trace_byte_size=trace_byte_size,
            n_samples=n_samples,
            n_time_shards=-(-n_samples // ctx.layout.shard_shape[-1]),
        )

        traces_written = _run_export_tasks(plan, tasks, initargs, in_process_state)
        if traces_written != ctx.total_live_traces:
            msg = f"Sharded export wrote {traces_written} traces, expected {ctx.total_live_traces}."
            raise RuntimeError(msg)
        tmp_output.replace(ctx.output_file)
    except BaseException:
        if tmp_output is not None:
            tmp_output.unlink(missing_ok=True)
        raise


def try_export_sharded_to_segy(
    segy_spec: SegySpec,
    input_path: UPath,
    output_path: UPath,
    selection_mask: NDArray[np.bool_] | None = None,
) -> bool:
    """Attempt direct streaming ``obstore`` export for a Zarr v3 sharded MDIO store.

    Args:
        segy_spec: Target SEG-Y specification for output headers and sample encoding.
        input_path: Universal path to the input MDIO Zarr store.
        output_path: Universal path to the output SEG-Y file.
        selection_mask: Optional boolean spatial mask restricting exported traces.

    Returns:
        ``True`` when the export was executed directly via the streaming shard exporter, or
        ``False`` when the store/output is ineligible (logging a warning) so the caller can fall
        back to the standard fsspec/Dask path.

    Raises:
        MDIOMissingVariableError: If ``segy_file_header`` is missing from the store.
        ValueError: If ``selection_mask`` shape mismatches or selects zero live traces.
    """
    require_obstore()
    if not hasattr(os, "pwrite"):
        logger.warning(
            "Direct 'obstore' SEG-Y export requires POSIX os.pwrite; falling back to standard fsspec/Dask export."
        )
        return False
    output_file = validate_local_output_path(output_path)
    if output_file is None:
        logger.warning(
            "Direct 'obstore' SEG-Y export currently targets local output paths (got protocol %r); "
            "falling back to standard fsspec/Dask export.",
            output_path.protocol,
        )
        return False

    storage_options = _normalize_storage_options(input_path)
    # Sharded stores are exclusively Zarr v3 (never rely on v2 consolidated metadata).
    zarr_group = zarr_open_group(
        input_path.as_posix(),
        mode="r",
        storage_options=storage_options,
        use_consolidated=False,
    )

    resolved = _resolve_sharded_store(zarr_group)
    if resolved is None:
        return False
    default_variable_name, data_array, layout = resolved

    if "segy_file_header" not in zarr_group:
        msg = (
            "MDIO does not contain SEG-Y file headers to write to output. "
            "Call mdio.update_segy_file_headers(...) to add textHeader and binaryHeader."
        )
        raise MDIOMissingVariableError(msg)

    # Validate header projection up front before touching output_path.
    header_array = zarr_group["headers"]
    project_headers_array(np.empty((0,), dtype=header_array.dtype), segy_spec)

    live_mask_zarr, tasks, total_live_traces = _plan_live_mask_and_tasks(
        zarr_group["trace_mask"],
        selection_mask,
        layout.shard_shape[:-1],
    )
    if total_live_traces == 0:
        msg = "No traces will be written out. Live mask is empty."
        raise ValueError(msg)

    file_header = zarr_group["segy_file_header"]
    text_header = _ensure_exportable_text_header(file_header.attrs["textHeader"])
    binary_header = _prepare_export_revision(segy_spec, dict(file_header.attrs["binaryHeader"]))
    factory = make_segy_factory(spec=segy_spec, binary_header=binary_header)

    ctx = _StagedExportContext(
        input_path=input_path.as_posix(),
        storage_options=storage_options,
        default_variable_name=default_variable_name,
        data_array=data_array,
        header_array=header_array,
        live_mask=live_mask_zarr,
        layout=layout,
        segy_spec=segy_spec,
        binary_header=binary_header,
        factory=factory,
        text_header_bytes=factory.create_textual_header(text_header),
        binary_header_bytes=factory.create_binary_header(binary_header),
        output_file=output_file,
        total_live_traces=total_live_traces,
    )
    _stage_and_run_export(ctx, tasks)
    return True
