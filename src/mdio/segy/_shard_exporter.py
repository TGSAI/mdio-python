"""Direct streaming Zarr v3 sharded export to local SEG-Y via ``obstore`` and ``os.pwrite``.

Mirrors the direct streaming ingestion path in :mod:`mdio.segy._shard_writer`:

- Opens the Zarr v3 sharded data array via :class:`~mdio.segy._shard_layout.ShardLayout` and
  reads trailing shard indices and coalesced inner-chunk byte ranges concurrently through Rust
  ``obstore`` (S3, GCS, Azure, local, memory).
- Streams one inner-chunk spatial block at a time with one-block async prefetch.
- Streams exact C-order trace offsets from ``trace_mask`` and writes serialized SEG-Y trace
  bytes directly to their final offsets in ``output_path`` via ``os.pwrite``, eliminating temporary
  block files and the serial ``concat_files`` merge pass.
"""

from __future__ import annotations

import base64
import itertools
import logging
import math
import os
import struct
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from psutil import virtual_memory
from zarr import open_group as zarr_open_group

from mdio.api.io import _normalize_storage_options
from mdio.core.config import MDIOSettings
from mdio.core.indexing import ChunkIterator
from mdio.segy._export_plan import _ShardTaskPlanner
from mdio.segy._obstore import warn_unsharded_obstore_fallback
from mdio.segy._pool import TRACE_HEADER_BYTES
from mdio.segy._pool import WORKER_BASE_BYTES
from mdio.segy._pool import PoolJob
from mdio.segy._pool import PoolPlan
from mdio.segy._pool import blosc_threads_per_worker
from mdio.segy._pool import iter_tasks
from mdio.segy._pool import memory_bounded_worker_count
from mdio.segy._shard_layout import ShardCodecSpec
from mdio.segy._shard_layout import ShardLayout
from mdio.segy._shard_reader import column_index_bytes
from mdio.segy._shard_reader import iter_shard_blocks
from mdio.segy.creation import make_segy_factory
from mdio.segy.creation import prepare_segy_file_headers
from mdio.segy.utilities import project_headers_array
from mdio.segy.utilities import resolve_projected_header_dtype

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from pathlib import Path

    from dask.array import Array as DaskArray
    from numpy.typing import NDArray
    from segy.factory import SegyFactory
    from segy.schema import SegySpec
    from upath import UPath
    from zarr import Array as zarr_Array
    from zarr import Group as zarr_Group

    from mdio.segy._export_plan import _ShardExportTask
    from mdio.segy._shard_layout import ShardGeometry
    from mdio.segy._shard_reader import EncodedBlock

logger = logging.getLogger(__name__)

_UNSUPPORTED_CF_ATTR_KEYS = ("scale_factor", "add_offset", "missing_value")
_BASE64_F32_BYTES = 4
_BASE64_F64_BYTES = 8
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
        if len(raw) in (_BASE64_F32_BYTES, _BASE64_F64_BYTES):
            fmt = "<f" if len(raw) == _BASE64_F32_BYTES else "<d"
            return math.isnan(struct.unpack(fmt, raw)[0])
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

    input_path: str
    storage_options: dict[str, Any] | None
    data_variable_name: str
    segy_spec: SegySpec
    binary_header: dict[str, int]
    output_path: str
    base_offset: int
    trace_byte_size: int
    geometry: ShardGeometry


@dataclass(frozen=True, slots=True)
class _ExportWorkerState:
    """Handles shared by all tasks in one export worker."""

    config: _ExportWorkerConfig
    header_array: zarr_Array[Any]
    layout: ShardLayout
    segy_factory: SegyFactory


def _export_worker_bytes(
    spec: ShardCodecSpec,
    array_shape: tuple[int, ...],
    *,
    trace_byte_size: int,
) -> int:
    """Estimate peak resident bytes of one streaming sharded export worker."""
    n_samples = int(array_shape[-1])
    spatial_shape = tuple(int(s) for s in array_shape[:-1])
    raw_trace_bytes = n_samples * spec.dtype.itemsize + TRACE_HEADER_BYTES
    trace_bytes = max(raw_trace_bytes, trace_byte_size)
    eff_shard = tuple(min(s, n) for s, n in zip(spec.shard_shape[:-1], spatial_shape, strict=True))
    eff_chunk = tuple(min(c, n) for c, n in zip(spec.chunk_shape[:-1], spatial_shape, strict=True))
    shard_traces = math.prod(eff_shard)
    block_traces = math.prod(eff_chunk)
    header_region_bytes = 2 * shard_traces * TRACE_HEADER_BYTES
    index_bytes = column_index_bytes(spec, n_samples)
    # Edge chunks still decode at the full, padded Zarr shape. Budget both sets of
    # encoded ranges at raw size alongside the trace buffer and one decoded chunk.
    chunk_bytes = math.prod(spec.chunk_shape) * spec.dtype.itemsize
    chunks_per_trace = -(-n_samples // spec.chunk_shape[-1])
    block_pipeline_bytes = (2 * chunks_per_trace + 1) * chunk_bytes + block_traces * trace_bytes
    return WORKER_BASE_BYTES + header_region_bytes + index_bytes + block_pipeline_bytes


def _plan_export(
    spec: ShardCodecSpec,
    array_shape: tuple[int, ...],
    tasks: Iterable[_ShardExportTask],
    export_cpus: int,
    *,
    trace_byte_size: int,
) -> tuple[PoolPlan, Iterator[_ShardExportTask]]:
    """Size the pool and look ahead at most one task beyond its RAM-bounded capacity."""
    remaining = iter(tasks)
    first = next(remaining, None)
    if first is None:
        msg = "No traces will be written out. Live mask is empty."
        raise ValueError(msg)
    worker_bytes = _export_worker_bytes(spec, array_shape, trace_byte_size=trace_byte_size)
    capacity = memory_bounded_worker_count(
        export_cpus,
        worker_bytes,
        memory=virtual_memory(),
        label="sharded export",
    )
    initial = [first, *itertools.islice(remaining, capacity)]
    num_tasks = len(initial) if len(initial) <= capacity else None
    num_workers = min(len(initial), capacity)
    blosc_threads = blosc_threads_per_worker(export_cpus, num_workers)
    plan = PoolPlan(num_workers, num_tasks, "shard", "Exporting shards", blosc_threads=blosc_threads)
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
) -> _ExportWorkerState:
    """Build Zarr, ``obstore``, and ``SegyFactory`` handles without mutating process threading."""
    if zarr_group is None:
        zarr_group = zarr_open_group(
            config.input_path, mode="r", storage_options=config.storage_options, use_consolidated=False
        )
    data_array = zarr_group.get_array(config.data_variable_name)
    return _ExportWorkerState(
        config=config,
        header_array=zarr_group.get_array("headers"),
        layout=ShardLayout.open(data_array, config.geometry, read_only=True),
        segy_factory=make_segy_factory(spec=config.segy_spec, binary_header=config.binary_header),
    )


def _read_projected_headers(
    header_array: zarr_Array[Any],
    segy_spec: SegySpec,
    origin_slices: tuple[slice, ...],
    local_slices: tuple[slice, ...],
) -> NDArray[Any]:
    """Read a shard-local slice of headers from ``header_array`` and project onto ``segy_spec``."""
    global_slices = tuple(
        slice(origin.start + local.start, origin.start + local.stop)
        for origin, local in zip(origin_slices, local_slices, strict=True)
    )
    return project_headers_array(np.asarray(header_array[global_slices]), segy_spec)


def _decode_and_write_block(  # noqa: PLR0913
    *,
    state: _ExportWorkerState,
    fd: int,
    fetched: EncodedBlock,
    block_slices: tuple[slice, ...],
    shard_live_mask: NDArray[np.bool_],
    row_cursors: NDArray[np.int64],
    block_headers: NDArray[Any],
) -> int:
    """Decode one inner spatial block's chunks and ``os.pwrite`` serialized traces to final offsets."""
    layout = state.layout
    block_live = shard_live_mask[block_slices]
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

    block_headers_live = block_headers[live_positions]

    outer_slices = block_slices[:-1]
    row_counts = np.asarray(block_live.sum(axis=-1, dtype=np.int64))
    starts = np.asarray(row_cursors[outer_slices])

    cursor = 0
    for outer_local in np.ndindex(block_live.shape[:-1]):
        cnt = int(row_counts[outer_local])
        if cnt == 0:
            continue
        trace_off = int(starts[outer_local])
        raw_segy = state.segy_factory.create_traces(
            block_headers_live[cursor : cursor + cnt],
            samples_buf[cursor : cursor + cnt],
        )
        _pwrite_all(fd, raw_segy, config.base_offset + trace_off * config.trace_byte_size)
        cursor += cnt

    # Blocks are visited in C order. Advance the row cursors once per block
    # instead of re-counting all preceding mask entries for every block.
    row_cursors[outer_slices] += row_counts
    return n_live


def _export_shard_with_state(state: _ExportWorkerState, task: _ShardExportTask) -> int:
    """Export one spatial shard column by pipelining ``obstore`` range GETs, decode, and ``pwrite``."""
    config = state.config
    layout = state.layout
    shard_live_mask = task.unpack_mask()
    chunk_spatial = layout.spec.chunk_shape[:-1]
    chunks = ChunkIterator(shard_live_mask.shape, chunk_spatial).iter_slices()
    live_blocks = [block for block in chunks if shard_live_mask[block].any()]

    # Fetch and project headers once for dense shards; for sparse masks (<50% bbox fill), fetch
    # per live inner block so dead header chunks inside the bounding box are not read needlessly.
    ndim_spatial = len(shard_live_mask.shape)
    hdr_starts = tuple(min(bs[d].start for bs in live_blocks) for d in range(ndim_spatial))
    hdr_stops = tuple(max(bs[d].stop for bs in live_blocks) for d in range(ndim_spatial))
    bbox_blocks = math.prod(-(-(hdr_stops[d] - hdr_starts[d]) // chunk_spatial[d]) for d in range(ndim_spatial))
    headers_region: NDArray[Any] | None = None
    if len(live_blocks) >= bbox_blocks * _SPARSE_HEADER_BBOX_RATIO:
        hdr_slices = tuple(slice(h0, h1) for h0, h1 in zip(hdr_starts, hdr_stops, strict=True))
        headers_region = _read_projected_headers(state.header_array, config.segy_spec, task.spatial_slices, hdr_slices)

    traces_written = 0
    row_cursors = task.shard_row_start.copy()
    blocks = iter_shard_blocks(layout, task.shard_spatial, live_blocks, config.geometry.shape[-1])
    fd = os.open(config.output_path, os.O_WRONLY)
    try:
        for block_slices, fetched in blocks:
            if headers_region is not None:
                hdr_block_slices = tuple(
                    slice(bs.start - h0, bs.stop - h0) for bs, h0 in zip(block_slices, hdr_starts, strict=True)
                )
                block_headers = headers_region[hdr_block_slices]
            else:
                block_headers = _read_projected_headers(
                    state.header_array, config.segy_spec, task.spatial_slices, block_slices
                )
            traces_written += _decode_and_write_block(
                state=state,
                fd=fd,
                fetched=fetched,
                block_slices=block_slices,
                shard_live_mask=shard_live_mask,
                row_cursors=row_cursors,
                block_headers=block_headers,
            )
    finally:
        os.close(fd)
        blocks.close()
    return traces_written


def _run_export_tasks(
    plan: PoolPlan,
    tasks: Iterator[_ShardExportTask],
    config: _ExportWorkerConfig,
    zarr_group: zarr_Group,
) -> int:
    """Choose spawn vs sequential in-process execution before starting; never retry failed writes."""
    job = PoolJob(config, _build_export_worker_state, _export_shard_with_state)
    local = partial(_build_export_worker_state, config, zarr_group=zarr_group)
    expected = 0

    def counted_tasks() -> Iterator[_ShardExportTask]:
        nonlocal expected
        for task in tasks:
            expected += task.live_traces
            yield task

    written = sum(iter_tasks(job, counted_tasks(), plan, local_state=local))
    if next(tasks, None) is not None:
        msg = "Sharded export stopped before consuming all planned tasks."
        raise RuntimeError(msg)
    if written != expected:
        msg = f"Sharded export wrote {written} traces, expected {expected}."
        raise RuntimeError(msg)
    return expected


def _resolve_sharded_store(
    zarr_group: zarr_Group,
) -> tuple[str, zarr_Array[Any], ShardCodecSpec] | None:
    """Validate MDIO Zarr group eligibility without opening an ``obstore`` handle in the parent."""
    attributes = zarr_group.attrs.get("attributes")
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

    data_array = zarr_group.get_array(default_variable_name)
    if data_array.shards is None:
        warn_unsharded_obstore_fallback("export", "fsspec/Dask export")
        return None

    if _has_unsupported_cf_coding(data_array):
        logger.warning(
            "Sharded array %r uses CF mask/scale coding unsupported by direct obstore export; "
            "falling back to standard fsspec/Dask export.",
            default_variable_name,
        )
        return None

    spec = ShardCodecSpec.from_array(data_array, read_only=True)
    if spec is None:
        return None
    return default_variable_name, data_array, spec


def try_export_sharded_to_segy(
    segy_spec: SegySpec,
    input_path: UPath,
    output_path: Path,
    selection_mask: NDArray[np.bool_] | DaskArray | zarr_Array[Any] | None = None,
) -> int | None:
    """Attempt direct streaming ``obstore`` export for a Zarr v3 sharded MDIO store.

    Propagates ``MDIOMissingVariableError`` from :func:`prepare_segy_file_headers` when
    ``segy_file_header`` is absent from the store. Incomplete ingestion or a mismatch
    between planned and written traces raises ``RuntimeError``.

    Args:
        segy_spec: Target SEG-Y specification for output headers and sample encoding.
        input_path: Universal path to the input MDIO Zarr store.
        output_path: Local staging path owned by the caller.
        selection_mask: Optional boolean spatial mask restricting exported traces.

    Returns:
        Expected file size in bytes for the caller to verify before publishing, or ``None``
        when ineligible so the caller can fall back to the standard fsspec/Dask path.

    Raises:
        ValueError: If array shapes mismatch or the selection contains no live traces.
    """
    if not hasattr(os, "pwrite"):
        logger.warning(
            "Direct 'obstore' SEG-Y export requires POSIX os.pwrite; falling back to standard fsspec/Dask export."
        )
        return None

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
        return None
    default_variable_name, data_array, codec_spec = resolved

    factory, binary_header, text_header_bytes, binary_header_bytes = prepare_segy_file_headers(zarr_group, segy_spec)

    # Validate header projection up front before touching output_path.
    header_array = zarr_group.get_array("headers")
    resolve_projected_header_dtype(header_array.dtype, segy_spec)

    trace_mask = zarr_group.get_array("trace_mask")
    if trace_mask.shape != data_array.shape[:-1] or header_array.shape != trace_mask.shape:
        msg = f"Shape mismatch: samples {data_array.shape}, headers {header_array.shape}, mask {trace_mask.shape}."
        raise ValueError(msg)
    planner = _ShardTaskPlanner(trace_mask, selection_mask, codec_spec.shard_shape[:-1])
    base_offset = len(text_header_bytes) + len(binary_header_bytes)
    trace_byte_size = int(factory.spec.trace.itemsize)
    plan, tasks = _plan_export(
        codec_spec,
        data_array.shape,
        planner,
        MDIOSettings().export_cpus,
        trace_byte_size=trace_byte_size,
    )

    with output_path.open("wb") as fp:
        fp.write(text_header_bytes)
        fp.write(binary_header_bytes)
    worker_config = _ExportWorkerConfig(
        input_path=input_path.as_posix(),
        storage_options=storage_options,
        data_variable_name=default_variable_name,
        segy_spec=segy_spec,
        binary_header=binary_header,
        output_path=os.fspath(output_path),
        base_offset=base_offset,
        trace_byte_size=trace_byte_size,
        geometry=codec_spec.geometry,
    )
    total_live_traces = _run_export_tasks(plan, tasks, worker_config, zarr_group)
    return base_offset + total_live_traces * trace_byte_size
