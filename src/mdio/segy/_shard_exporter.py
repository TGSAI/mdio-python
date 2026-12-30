"""Direct streaming Zarr v3 export to local or cloud SEG-Y via ``obstore``.

Each task owns a spatial column of storage objects. Read whole chunks or indexed shard
ranges, then write live traces in C order directly to their planned offsets.
"""

from __future__ import annotations

import base64
import itertools
import logging
import math
import os
import struct
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from psutil import virtual_memory
from upath import UPath
from zarr import open_group as zarr_open_group

from mdio.api.io import _zarr_target
from mdio.core.config import MDIOSettings
from mdio.core.indexing import ChunkIterator
from mdio.segy._chunk_reader import chunk_read_buffer_bytes
from mdio.segy._chunk_reader import iter_chunk_column
from mdio.segy._cloud_export import stream_cloud_segy
from mdio.segy._export_plan import _ExportTaskPlanner
from mdio.segy._pool import WORKER_BASE_BYTES
from mdio.segy._pool import PoolJob
from mdio.segy._pool import PoolPlan
from mdio.segy._pool import blosc_threads_per_worker
from mdio.segy._pool import iter_tasks
from mdio.segy._pool import memory_bounded_worker_count
from mdio.segy._shard_layout import ChunkCodecSpec
from mdio.segy._shard_layout import ChunkLayout
from mdio.segy._shard_layout import ShardCodecSpec
from mdio.segy._shard_layout import ShardLayout
from mdio.segy._shard_reader import DEFAULT_INDEX_CACHE_BYTES
from mdio.segy._shard_reader import ShardIndexCache
from mdio.segy._shard_reader import column_index_bytes
from mdio.segy._shard_reader import iter_shard_blocks
from mdio.segy.creation import _LOCAL_PROTOCOLS
from mdio.segy.creation import prepare_segy_file_headers
from mdio.segy.creation import validate_local_output_path
from mdio.segy.utilities import project_headers_array
from mdio.segy.utilities import resolve_projected_header_dtype

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray
    from segy.factory import SegyFactory
    from segy.schema import SegySpec
    from segy.schema import TraceSpec
    from zarr import Array as zarr_Array
    from zarr import Group as zarr_Group
    from zarr.storage import ObjectStore as ZarrObjectStore

    from mdio.api.io import MDIOStore
    from mdio.segy._cloud_export import WriteAt
    from mdio.segy._export_plan import _ExportTask
    from mdio.segy._shard_layout import ShardGeometry
    from mdio.segy._shard_reader import BlockSlices

logger = logging.getLogger(__name__)

_UNSUPPORTED_CF_ATTR_KEYS = ("scale_factor", "add_offset", "missing_value", "_Unsigned")
_FILL_FLOATS = (struct.Struct("<f"), struct.Struct("<d"))
_SERIALIZATION_BATCH_BYTES = 8 * 1024**2
# Fetch headers per live inner block instead of the full shard bounding box when live block fill
# density falls below 50%, avoiding read amplification on sparse selection masks.
_SPARSE_HEADER_BBOX_RATIO = 0.5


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
        for fmt in _FILL_FLOATS:
            if len(raw) == fmt.size:
                return math.isnan(fmt.unpack(raw)[0])
    return False


def _has_unsupported_cf_coding(data_array: zarr_Array[Any]) -> bool:
    """Return True if xarray ``mask_and_scale`` would transform values from raw Zarr chunks."""
    attrs = data_array.attrs
    if any(k in attrs for k in _UNSUPPORTED_CF_ATTR_KEYS):
        return True
    if "_FillValue" in attrs:
        # xarray writes base64 NaN _FillValue on Zarr v3 float arrays; treat NaN/None as a no-op.
        return not (np.issubdtype(data_array.dtype, np.floating) and _is_nan_fill_value(attrs["_FillValue"]))
    return False


@dataclass(frozen=True, slots=True)
class _ExportWorkerConfig:
    """Picklable per-export configuration passed once to each worker initializer."""

    input_path: str | ZarrObjectStore[Any]
    storage_options: dict[str, Any] | None
    data_variable_name: str
    segy_factory: SegyFactory
    header_dtype: np.dtype[Any]
    base_offset: int
    trace_byte_size: int
    geometry: ShardGeometry


@dataclass(frozen=True, slots=True)
class _ExportWorkerState:
    """Handles shared by all tasks in one export worker."""

    config: _ExportWorkerConfig
    header_array: zarr_Array[Any]
    layout: ChunkLayout
    index_cache: ShardIndexCache | None = None


def _traces_per_batch(trace_byte_size: int) -> int:
    """Bound SEG-Y serialization buffers even when one row spans the entire block."""
    return max(1, _SERIALIZATION_BATCH_BYTES // trace_byte_size)


def _export_worker_bytes(
    spec: ChunkCodecSpec,
    trace: TraceSpec,
    *,
    buffered_header_bytes: int,
) -> int:
    """Estimate peak resident bytes of one streaming export worker."""
    n_samples = spec.metadata.shape[-1]
    spatial_shape = spec.metadata.shape[:-1]
    raw_trace_bytes = n_samples * spec.dtype.itemsize + trace.header.itemsize
    trace_bytes = max(raw_trace_bytes, trace.itemsize)
    eff_region = tuple(min(s, n) for s, n in zip(spec.geometry.spatial_block, spatial_shape, strict=True))
    eff_chunk = tuple(min(c, n) for c, n in zip(spec.chunk_shape[:-1], spatial_shape, strict=True))
    block_traces = math.prod(eff_chunk)
    header_region_bytes = math.prod(eff_region) * buffered_header_bytes
    # Edge chunks still decode at the full, padded Zarr shape.
    chunk_bytes = math.prod(spec.chunk_shape) * spec.dtype.itemsize
    chunks_per_trace = -(-n_samples // spec.chunk_shape[-1])
    if isinstance(spec, ShardCodecSpec):
        read_bytes = column_index_bytes(spec, n_samples) + 2 * chunks_per_trace * chunk_bytes
    else:
        read_bytes = chunk_read_buffer_bytes(chunk_bytes, chunks_per_trace)
    # Decoding holds a padded chunk and its live selection. Afterwards, create_traces
    # holds a structured array, with either serialized bytes or conversion buffers.
    batch_bytes = min(block_traces * trace.itemsize, max(trace.itemsize, _SERIALIZATION_BATCH_BYTES))
    scratch_bytes = max(2 * chunk_bytes, 3 * batch_bytes)
    return WORKER_BASE_BYTES + header_region_bytes + read_bytes + scratch_bytes + block_traces * trace_bytes


def _plan_export(
    tasks: Iterable[_ExportTask],
    export_cpus: int,
    *,
    worker_bytes: int,
) -> tuple[PoolPlan, Iterator[_ExportTask]]:
    """Size the pool and look ahead at most one task beyond its RAM-bounded capacity."""
    remaining = iter(tasks)
    first = next(remaining, None)
    if first is None:
        msg = "No traces will be written out. Live mask is empty."
        raise ValueError(msg)
    capacity = memory_bounded_worker_count(
        export_cpus,
        worker_bytes,
        memory=virtual_memory(),
        label="streaming export",
    )
    initial = [first, *itertools.islice(remaining, capacity)]
    num_tasks = len(initial) if len(initial) <= capacity else None
    num_workers = min(len(initial), capacity)
    blosc_threads = blosc_threads_per_worker(export_cpus, num_workers)
    plan = PoolPlan(num_workers, num_tasks, "column", "Exporting trace columns", blosc_threads=blosc_threads)
    return plan, itertools.chain(initial, remaining)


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


def _build_export_worker_state(
    config: _ExportWorkerConfig,
    *,
    zarr_group: zarr_Group | None = None,
    index_cache: ShardIndexCache | None = None,
) -> _ExportWorkerState:
    """Open worker-local Zarr and ``obstore`` handles."""
    if zarr_group is None:
        zarr_group = zarr_open_group(
            config.input_path, mode="r", storage_options=config.storage_options, use_consolidated=False
        )
    data_array = zarr_group.get_array(config.data_variable_name)
    return _ExportWorkerState(
        config=config,
        header_array=zarr_group.get_array("headers"),
        layout=ChunkLayout.open_for_export(data_array, config.geometry),
        index_cache=index_cache,
    )


def _read_projected_headers(
    state: _ExportWorkerState,
    origin_slices: tuple[slice, ...],
    local_slices: tuple[slice, ...],
) -> NDArray[Any]:
    """Read a column-local slice of headers and project onto the export layout."""
    global_slices = tuple(
        slice(origin.start + local.start, origin.start + local.stop)
        for origin, local in zip(origin_slices, local_slices, strict=True)
    )
    return project_headers_array(np.asarray(state.header_array[global_slices]), state.config.header_dtype)


def _decode_and_write_block(  # noqa: PLR0913
    *,
    state: _ExportWorkerState,
    write_at: WriteAt,
    fetched: Iterable[tuple[int, memoryview]],
    block_slices: tuple[slice, ...],
    live_mask: NDArray[np.bool_],
    row_cursors: NDArray[np.int64],
    block_headers: NDArray[Any],
) -> int:
    """Decode one spatial block's chunks and write serialized traces to final offsets."""
    layout = state.layout
    block_live = live_mask[block_slices]
    live_positions = np.nonzero(block_live)
    n_live = len(live_positions[0])
    if n_live == 0:
        return 0

    config = state.config
    spec = layout.spec
    n_samples = config.geometry.shape[-1]
    samples_buf = np.full((n_live, n_samples), spec.fill_value, dtype=spec.dtype)
    chunk_depth = spec.chunk_shape[-1]
    for start, raw_bytes in fetched:
        width = min(chunk_depth, n_samples - start)
        decoded = layout.decode_chunk(raw_bytes)
        samples_buf[:, start : start + width] = decoded[..., :width][live_positions]
        del decoded, raw_bytes

    block_headers_live = block_headers[live_positions]

    outer_slices = block_slices[:-1]
    row_counts = np.asarray(block_live.sum(axis=-1, dtype=np.int64))
    starts = np.asarray(row_cursors[outer_slices])

    batch_size = _traces_per_batch(config.trace_byte_size)
    step = config.trace_byte_size
    cursor = 0
    view = memoryview(b"")
    for cnt, trace_off in zip(row_counts.flat, starts.flat, strict=True):
        remaining = int(cnt)
        off = config.base_offset + int(trace_off) * step
        while remaining:
            if not view:
                group = slice(cursor, min(cursor + batch_size, n_live))
                raw_segy = config.segy_factory.create_traces(block_headers_live[group], samples_buf[group])
                if len(raw_segy) != (group.stop - group.start) * step:
                    msg = f"Unexpected serialized SEG-Y byte count at trace {int(trace_off)}."
                    raise RuntimeError(msg)
                view = memoryview(raw_segy)
            take = min(remaining, len(view) // step)
            write_at(view[: take * step], off)
            view = view[take * step :]
            remaining -= take
            cursor += take
            off += take * step

    # Blocks are visited in C order. Advance the row cursors once per block
    # instead of re-counting all preceding mask entries for every block.
    row_cursors[outer_slices] += row_counts
    return n_live


def _iter_export_blocks(
    layout: ChunkLayout,
    spatial: tuple[int, ...],
    live_blocks: list[BlockSlices],
    n_samples: int,
    *,
    index_cache: ShardIndexCache | None = None,
) -> Generator[tuple[BlockSlices, Iterable[tuple[int, memoryview]]]]:
    """Yield encoded sample chunks for each live spatial block in C order."""
    if isinstance(layout, ShardLayout):
        yield from iter_shard_blocks(layout, spatial, live_blocks, n_samples, index_cache=index_cache)
    else:
        # A standalone chunk column contains exactly one spatial block.
        with closing(iter_chunk_column(layout, spatial, n_samples)) as chunks:
            yield live_blocks[0], chunks


def _encode_column(state: _ExportWorkerState, task: _ExportTask, write_at: WriteAt) -> int:
    """Export one spatial column to disjoint ranges in a local file or cloud window."""
    config = state.config
    layout = state.layout
    live_mask = task.unpack_mask()
    chunk_spatial = layout.spec.chunk_shape[:-1]
    chunks = ChunkIterator(live_mask.shape, chunk_spatial).iter_slices()
    live_blocks = [block for block in chunks if live_mask[block].any()]

    # Fetch and project headers once for dense shards; for sparse masks (<50% bbox fill), fetch
    # per live inner block so dead header chunks inside the bounding box are not read needlessly.
    ndim_spatial = live_mask.ndim
    hdr_starts = tuple(min(bs[d].start for bs in live_blocks) for d in range(ndim_spatial))
    hdr_stops = tuple(max(bs[d].stop for bs in live_blocks) for d in range(ndim_spatial))
    bbox_blocks = math.prod(-(-(hdr_stops[d] - hdr_starts[d]) // chunk_spatial[d]) for d in range(ndim_spatial))
    headers_region: NDArray[Any] | None = None
    if len(live_blocks) >= bbox_blocks * _SPARSE_HEADER_BBOX_RATIO:
        hdr_slices = tuple(slice(h0, h1) for h0, h1 in zip(hdr_starts, hdr_stops, strict=True))
        headers_region = _read_projected_headers(state, task.spatial_slices, hdr_slices)

    traces_written = 0
    row_cursors = task.row_start.copy()
    blocks = _iter_export_blocks(
        layout, task.spatial_index, live_blocks, config.geometry.shape[-1], index_cache=state.index_cache
    )
    with closing(blocks):
        for block_slices, fetched in blocks:
            if headers_region is not None:
                hdr_block_slices = tuple(
                    slice(bs.start - h0, bs.stop - h0) for bs, h0 in zip(block_slices, hdr_starts, strict=True)
                )
                block_headers = headers_region[hdr_block_slices]
            else:
                block_headers = _read_projected_headers(state, task.spatial_slices, block_slices)
            traces_written += _decode_and_write_block(
                state=state,
                write_at=write_at,
                fetched=fetched,
                block_slices=block_slices,
                live_mask=live_mask,
                row_cursors=row_cursors,
                block_headers=block_headers,
            )
    return traces_written


def _export_column(output_path: Path, state: _ExportWorkerState, task: _ExportTask) -> int:
    """Write one column directly to its final local file offsets."""
    fd = os.open(output_path, os.O_WRONLY)
    try:
        return _encode_column(state, task, partial(_pwrite_all, fd))
    finally:
        os.close(fd)


def _run_export_tasks(
    plan: PoolPlan,
    tasks: Iterator[_ExportTask],
    config: _ExportWorkerConfig,
    zarr_group: zarr_Group,
    output_path: Path,
) -> int:
    """Choose spawn vs sequential in-process execution before starting; never retry failed writes."""
    job = PoolJob(config, _build_export_worker_state, partial(_export_column, output_path))
    local = partial(_build_export_worker_state, config, zarr_group=zarr_group)
    expected = 0

    def counted_tasks() -> Iterator[_ExportTask]:
        nonlocal expected
        for task in tasks:
            expected += task.live_traces
            yield task

    written = sum(iter_tasks(job, counted_tasks(), plan, local_state=local))
    if next(tasks, None) is not None:
        msg = "Streaming export stopped before consuming all planned tasks."
        raise RuntimeError(msg)
    if written != expected:
        msg = f"Streaming export wrote {written} traces, expected {expected}."
        raise RuntimeError(msg)
    return expected


def _resolve_export_store(
    zarr_group: zarr_Group,
) -> tuple[str, zarr_Array[Any], ChunkCodecSpec] | None:
    """Validate MDIO Zarr group eligibility for direct reads."""
    attributes = zarr_group.attrs.get("attributes")
    if not isinstance(attributes, dict) or "defaultVariableName" not in attributes:
        logger.warning("Direct export requires 'attributes.defaultVariableName'.")
        return None
    default_variable_name = attributes["defaultVariableName"]
    if default_variable_name not in zarr_group or "headers" not in zarr_group or "trace_mask" not in zarr_group:
        logger.warning(
            "MDIO store is missing required variables (%r, 'headers', or 'trace_mask').",
            default_variable_name,
        )
        return None

    data_array = zarr_group.get_array(default_variable_name)
    if _has_unsupported_cf_coding(data_array):
        logger.warning(
            "Array %r uses CF mask/scale coding unsupported by direct obstore export.",
            default_variable_name,
        )
        return None

    spec = ChunkCodecSpec.for_export(data_array)
    if spec is None:
        return None
    return default_variable_name, data_array, spec


def try_stream_to_segy(
    segy_spec: SegySpec,
    input_path: MDIOStore,
    output_path: Path | UPath,
    selection_mask: NDArray[np.bool_] | None = None,
) -> int | None:
    """Attempt direct streaming ``obstore`` export for a chunked or sharded Zarr v3 MDIO store.

    Propagates ``MDIOMissingVariableError`` from :func:`prepare_segy_file_headers` when
    ``segy_file_header`` is absent from the store. Incomplete ingestion or a mismatch
    between planned and written traces raises ``RuntimeError``.

    Args:
        segy_spec: Target SEG-Y specification for output headers and sample encoding.
        input_path: Local path or native Zarr store for the input MDIO dataset.
        output_path: Local staging path or a validated remote destination.
        selection_mask: Optional boolean spatial mask restricting exported traces.

    Returns:
        Expected file size in bytes for the caller to verify before publishing, or ``None``
        when ineligible so the caller can fall back to the standard Dask path.

    Raises:
        ValueError: If array shapes mismatch or the selection contains no live traces.
    """
    if isinstance(output_path, UPath) and output_path.protocol in _LOCAL_PROTOCOLS:
        output_path = validate_local_output_path(output_path)
    if not isinstance(output_path, UPath) and not hasattr(os, "pwrite"):
        logger.warning("Direct 'obstore' SEG-Y export requires POSIX os.pwrite; falling back to standard Dask export.")
        return None

    store, storage_options = _zarr_target(input_path)
    # Inspect the actual array metadata without relying on consolidated metadata.
    zarr_group = zarr_open_group(
        store,
        mode="r",
        storage_options=storage_options,
        use_consolidated=False,
    )

    resolved = _resolve_export_store(zarr_group)
    if resolved is None:
        return None
    default_variable_name, data_array, codec_spec = resolved

    factory, file_header = prepare_segy_file_headers(zarr_group, segy_spec)

    # Validate header projection up front before touching output_path.
    header_array = zarr_group.get_array("headers")
    header_dtype = resolve_projected_header_dtype(header_array.dtype, segy_spec)

    trace_mask = zarr_group.get_array("trace_mask")
    if trace_mask.shape != data_array.shape[:-1] or header_array.shape != trace_mask.shape:
        msg = f"Shape mismatch: samples {data_array.shape}, headers {header_array.shape}, mask {trace_mask.shape}."
        raise ValueError(msg)
    planner = _ExportTaskPlanner(
        trace_mask,
        selection_mask,
        codec_spec.geometry.spatial_block,
        inner_block=codec_spec.chunk_shape[:-1],
    )
    base_offset = len(file_header)
    trace = factory.spec.trace
    trace_byte_size = trace.itemsize
    # The stored and projected headers can coexist during field projection.
    worker_bytes = _export_worker_bytes(
        codec_spec,
        trace,
        buffered_header_bytes=header_array.dtype.itemsize + header_dtype.itemsize,
    )
    cpus = MDIOSettings().export_cpus
    worker_config = _ExportWorkerConfig(
        input_path=store,
        storage_options=storage_options,
        data_variable_name=default_variable_name,
        segy_factory=factory,
        header_dtype=header_dtype,
        base_offset=0 if isinstance(output_path, UPath) else base_offset,
        trace_byte_size=trace_byte_size,
        geometry=codec_spec.geometry,
    )
    if isinstance(output_path, UPath):
        index_cache = ShardIndexCache(DEFAULT_INDEX_CACHE_BYTES) if isinstance(codec_spec, ShardCodecSpec) else None
        state = _build_export_worker_state(worker_config, zarr_group=zarr_group, index_cache=index_cache)
        return stream_cloud_segy(
            output_path,
            file_header,
            planner,
            partial(_encode_column, state),
            trace_bytes=trace_byte_size,
            worker_bytes=worker_bytes,
            cpus=cpus,
            index_cache_bytes=index_cache.max_bytes if index_cache is not None else 0,
        )

    plan, tasks = _plan_export(planner, cpus, worker_bytes=worker_bytes)
    output_path.write_bytes(file_header)
    total_live_traces = _run_export_tasks(plan, tasks, worker_config, zarr_group, output_path)
    return base_offset + total_live_traces * trace_byte_size
