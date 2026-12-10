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
import struct
from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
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
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import _get_loop as zarr_get_loop

from mdio.api.io import _normalize_storage_options
from mdio.constants import ZarrFormat
from mdio.core.config import MDIOSettings
from mdio.exceptions import MDIOMissingVariableError
from mdio.segy._shard_writer import _EMPTY_CHUNK_SENTINEL
from mdio.segy._shard_writer import ShardLayout
from mdio.segy.creation import _ensure_exportable_text_header
from mdio.segy.creation import _prepare_export_revision
from mdio.segy.creation import make_segy_factory
from mdio.segy.utilities import project_headers_array

try:
    import obstore

    _OBSTORE_AVAILABLE = True
except ImportError:
    obstore = None  # type: ignore[assignment]
    _OBSTORE_AVAILABLE = False

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from segy.factory import SegyFactory
    from segy.schema import SegySpec
    from upath import UPath
    from zarr import Array as zarr_Array

logger = logging.getLogger(__name__)

_WORKER_BASE_BYTES = 256 * 1024**2
_TRACE_HEADER_BYTES = 240
_WORKER_MEMORY_TOTAL_FRACTION = 0.75
_WORKER_MEMORY_AVAILABLE_FRACTION = 0.9
_MAX_BLOSC_THREADS_PER_WORKER = 4
_EMPTY_SENTINEL_U64 = int(_EMPTY_CHUNK_SENTINEL)
_UNSUPPORTED_CF_ATTR_KEYS = ("scale_factor", "add_offset", "missing_value")
_BASE64_F32_BYTES = 4
_BASE64_F64_BYTES = 8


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
        if len(raw) == _BASE64_F64_BYTES:
            return math.isnan(struct.unpack("<d", raw)[0])
        if len(raw) == _BASE64_F32_BYTES:
            return math.isnan(struct.unpack("<f", raw)[0])
    return False


def _has_unsupported_cf_coding(data_array: zarr_Array) -> bool:
    """Return True if xarray ``mask_and_scale`` would transform values from raw Zarr chunks."""
    attrs = data_array.attrs
    if any(k in attrs for k in _UNSUPPORTED_CF_ATTR_KEYS):
        return True
    if "_FillValue" in attrs:
        # Floating-point arrays with NaN/_FillValue=None are a no-op under xarray CFMaskCoder.
        if not np.issubdtype(data_array.dtype, np.floating):
            return True
        if not _is_nan_fill_value(attrs["_FillValue"]):
            return True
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
    shard_live_mask: NDArray[np.bool_]
    shard_row_start: NDArray[np.int64] | int


@dataclass(frozen=True, slots=True)
class _ExportWorkerState:
    """Per-process handles initialized once by :func:`_export_worker_init`."""

    data_array: zarr_Array
    header_array: zarr_Array
    layout: ShardLayout
    segy_spec: SegySpec
    segy_factory: SegyFactory
    output_path: str
    base_offset: int
    trace_byte_size: int
    n_samples: int
    n_time_shards: int


_worker_state: _ExportWorkerState | None = None


def _export_worker_bytes(layout: ShardLayout, n_samples: int) -> int:
    """Estimate peak resident bytes of one streaming sharded export worker."""
    trace_bytes = n_samples * layout.dtype.itemsize + _TRACE_HEADER_BYTES
    shard_traces = int(np.prod(layout.shard_shape[:-1], dtype=np.int64))
    block_traces = int(np.prod(layout.chunk_shape[:-1], dtype=np.int64))
    header_region_bytes = 2 * shard_traces * _TRACE_HEADER_BYTES
    # Double-buffered inner spatial block (current decode + prefetched ranges + SEG-Y serialization).
    block_pipeline_bytes = 3 * block_traces * trace_bytes
    return _WORKER_BASE_BYTES + header_region_bytes + block_pipeline_bytes


def _plan_export(layout: ShardLayout, n_samples: int, num_tasks: int, export_cpus: int) -> _ExportPlan:
    """Compute RAM-bounded worker process count and Blosc thread budget."""
    requested_workers = max(1, min(num_tasks, export_cpus))
    worker_bytes = _export_worker_bytes(layout, n_samples)
    memory = virtual_memory()
    budget = min(
        int(memory.total * _WORKER_MEMORY_TOTAL_FRACTION),
        int(memory.available * _WORKER_MEMORY_AVAILABLE_FRACTION),
    )
    num_workers = max(1, min(requested_workers, budget // max(1, worker_bytes)))
    if num_workers < requested_workers:
        logger.warning(
            "Reduced sharded export workers from %s to %s to keep estimated memory within %s bytes.",
            requested_workers,
            num_workers,
            budget,
        )
    blosc_threads = min(_MAX_BLOSC_THREADS_PER_WORKER, max(1, export_cpus // max(1, num_workers)))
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


def _export_worker_init(
    input_path: str,
    storage_options: dict[str, Any] | None,
    use_consolidated: bool,
    data_variable_name: str,
    segy_spec: SegySpec,
    binary_header: dict[str, int],
    output_path: str,
    base_offset: int,
    trace_byte_size: int,
    blosc_threads: int,
) -> None:
    """Initialize per-process Zarr, ``obstore``, and ``SegyFactory`` handles once per worker."""
    global _worker_state  # noqa: PLW0603
    numcodecs.blosc.set_nthreads(blosc_threads)
    zarr_group = zarr_open_group(
        input_path,
        mode="r",
        storage_options=storage_options,
        use_consolidated=use_consolidated,
    )
    data_array = zarr_group[data_variable_name]
    header_array = zarr_group["headers"]
    layout = ShardLayout.from_array(data_array)
    if layout is None:
        msg = f"Expected sharded Zarr v3 array for {data_variable_name!r} inside export worker."
        raise RuntimeError(msg)

    segy_factory = make_segy_factory(spec=segy_spec, binary_header=binary_header)
    n_samples = int(data_array.shape[-1])
    n_time_shards = -(-n_samples // layout.shard_shape[-1])
    _worker_state = _ExportWorkerState(
        data_array=data_array,
        header_array=header_array,
        layout=layout,
        segy_spec=segy_spec,
        segy_factory=segy_factory,
        output_path=output_path,
        base_offset=base_offset,
        trace_byte_size=trace_byte_size,
        n_samples=n_samples,
        n_time_shards=n_time_shards,
    )


def _decode_and_write_block(
    state: _ExportWorkerState,
    fd: int,
    fetched: list[tuple[int, list[int], list[bytes]]],
    block_slices: tuple[slice, ...],
    shard_live_mask: NDArray[np.bool_],
    shard_row_start: NDArray[np.int64] | int,
    headers_region: NDArray[Any],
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

    block_headers_live = headers_region[block_slices][live_positions]

    if block_live.ndim == 1:
        c_last = block_slices[0].start
        preceding = int(np.count_nonzero(shard_live_mask[:c_last]))
        trace_off = int(shard_row_start) + preceding
        raw_segy = state.segy_factory.create_traces(block_headers_live, samples_buf)
        _pwrite_all(fd, raw_segy, state.base_offset + trace_off * state.trace_byte_size)
        return n_live

    outer_slices = block_slices[:-1]
    c_last = block_slices[-1].start
    preceding_in_shard = shard_live_mask[(*outer_slices, slice(0, c_last))].sum(axis=-1, dtype=np.int64)
    row_counts = block_live.sum(axis=-1, dtype=np.int64)
    outer_starts = tuple(s.start for s in outer_slices)

    cursor = 0
    for outer_local in np.ndindex(block_live.shape[:-1]):
        cnt = int(row_counts[outer_local])
        if cnt == 0:
            continue
        outer_in_shard = tuple(o0 + ol for o0, ol in zip(outer_starts, outer_local, strict=True))
        trace_off = int(shard_row_start[outer_in_shard]) + int(preceding_in_shard[outer_local])  # type: ignore[index]
        raw_segy = state.segy_factory.create_traces(
            block_headers_live[cursor : cursor + cnt],
            samples_buf[cursor : cursor + cnt],
        )
        _pwrite_all(fd, raw_segy, state.base_offset + trace_off * state.trace_byte_size)
        cursor += cnt

    return n_live


def _export_shard_worker(task: _ShardExportTask) -> int:
    """Export one spatial shard column by pipelining ``obstore`` range GETs, decode, and ``pwrite``."""
    state = _worker_state
    if state is None:
        msg = "Export worker state was not initialized."
        raise RuntimeError(msg)

    layout = state.layout
    loop = zarr_get_loop()
    prefix = layout.key_prefix
    shard_paths = [
        f"{prefix}/{chunk_key}" if prefix else chunk_key
        for chunk_key in (
            layout.metadata.encode_chunk_key((*task.shard_spatial, t))
            for t in range(state.n_time_shards)
        )
    ]

    # 1. Fetch all time-shard trailing indices concurrently.
    indices = asyncio.run_coroutine_threadsafe(
        _fetch_column_indices_async(layout, shard_paths),
        loop,
    ).result()

    # 2. Identify live inner spatial blocks inside this shard column (C-order).
    chunk_spatial = layout.chunk_shape[:-1]
    region_shape = task.shard_live_mask.shape
    grid_counts = tuple(-(-r // c) for r, c in zip(region_shape, chunk_spatial, strict=True))
    live_blocks: list[tuple[tuple[int, ...], tuple[slice, ...]]] = []
    for local_spatial in np.ndindex(grid_counts):
        block_slices = tuple(
            slice(idx * c, min((idx + 1) * c, r))
            for idx, c, r in zip(local_spatial, chunk_spatial, region_shape, strict=True)
        )
        if np.any(task.shard_live_mask[block_slices]):
            live_blocks.append((local_spatial, block_slices))

    if not live_blocks:
        return 0

    # 3. Fetch and project headers once for this shard column (compact 2D/N-1D array).
    headers_region = project_headers_array(np.asarray(state.header_array[task.spatial_slices]), state.segy_spec)

    # 4. Pipeline S3 range GETs (block i+1) with Blosc decode + SEG-Y serialize + os.pwrite (block i).
    def _submit_fetch(local_spatial: tuple[int, ...]) -> Future[list[tuple[int, list[int], list[bytes]]]]:
        return asyncio.run_coroutine_threadsafe(
            _fetch_block_ranges_async(layout, shard_paths, indices, local_spatial, state.n_samples),
            loop,
        )

    traces_written = 0
    fd = os.open(state.output_path, os.O_WRONLY)
    try:
        next_fut = _submit_fetch(live_blocks[0][0])
        for idx, (_local_spatial, block_slices) in enumerate(live_blocks):
            fetched = next_fut.result()
            if idx + 1 < len(live_blocks):
                next_fut = _submit_fetch(live_blocks[idx + 1][0])
            traces_written += _decode_and_write_block(
                state=state,
                fd=fd,
                fetched=fetched,
                block_slices=block_slices,
                shard_live_mask=task.shard_live_mask,
                shard_row_start=task.shard_row_start,
                headers_region=headers_region,
            )
    finally:
        os.close(fd)

    return traces_written


def _build_shard_tasks(
    live_mask: NDArray[np.bool_],
    shard_spatial_shape: tuple[int, ...],
) -> list[_ShardExportTask]:
    """Partition ``live_mask`` into non-empty spatial shard tasks with exact C-order trace offsets."""
    spatial_shape = live_mask.shape
    shard_counts = tuple(-(-s // d) for s, d in zip(spatial_shape, shard_spatial_shape, strict=True))
    tasks: list[_ShardExportTask] = []

    if live_mask.ndim == 1:
        for (si,) in np.ndindex(shard_counts):
            j0 = si * shard_spatial_shape[0]
            j1 = min(j0 + shard_spatial_shape[0], spatial_shape[0])
            sub_mask = np.ascontiguousarray(live_mask[j0:j1])
            if not np.any(sub_mask):
                continue
            start_trace = int(np.count_nonzero(live_mask[:j0]))
            tasks.append(
                _ShardExportTask(
                    shard_spatial=(si,),
                    spatial_slices=(slice(j0, j1),),
                    shard_live_mask=sub_mask,
                    shard_row_start=start_trace,
                )
            )
        return tasks

    row_totals = live_mask.sum(axis=-1, dtype=np.int64)
    row_base = (np.cumsum(row_totals.ravel(), dtype=np.int64) - row_totals.ravel()).reshape(row_totals.shape)

    # Pre-compute per-outer-row live counts per last-axis shard strip (tiny: outer_shape x n_last_shards).
    last_d = shard_spatial_shape[-1]
    n_last_shards = shard_counts[-1]
    strip_prefix = np.zeros((*row_totals.shape, n_last_shards), dtype=np.int64)
    running = np.zeros(row_totals.shape, dtype=np.int64)
    for last_idx in range(n_last_shards):
        strip_prefix[..., last_idx] = running
        j0 = last_idx * last_d
        j1 = min(j0 + last_d, spatial_shape[-1])
        running += live_mask[..., j0:j1].sum(axis=-1, dtype=np.int64)

    for shard_spatial in np.ndindex(shard_counts):
        spatial_slices = tuple(
            slice(idx * d, min((idx + 1) * d, s))
            for idx, d, s in zip(shard_spatial, shard_spatial_shape, spatial_shape, strict=True)
        )
        sub_mask = np.ascontiguousarray(live_mask[spatial_slices])
        if not np.any(sub_mask):
            continue
        outer_slices = spatial_slices[:-1]
        last_idx = shard_spatial[-1]
        shard_row_start = np.ascontiguousarray(
            row_base[outer_slices] + strip_prefix[(*outer_slices, last_idx)],
            dtype=np.int64,
        )
        tasks.append(
            _ShardExportTask(
                shard_spatial=shard_spatial,
                spatial_slices=spatial_slices,
                shard_live_mask=sub_mask,
                shard_row_start=shard_row_start,
            )
        )

    return tasks


def try_export_sharded_to_segy(
    segy_spec: SegySpec,
    input_path: UPath,
    output_path: UPath,
    selection_mask: NDArray[np.bool_] | None = None,
) -> bool:
    """Attempt direct streaming ``obstore`` export for a Zarr v3 sharded MDIO store.

    Returns ``True`` when the export was executed directly via the streaming shard exporter, or
    ``False`` when the store/output is ineligible and the caller should fall back to the Dask path.

    Raises:
        MDIOMissingVariableError: If ``segy_file_header`` is missing from the store.
        ValueError: If ``selection_mask`` shape mismatches or selects zero live traces, or if
            ``segy_spec`` requests trace header fields absent from MDIO.
    """
    if not _OBSTORE_AVAILABLE or not hasattr(os, "pwrite"):
        return False
    if output_path.protocol not in ("", "file"):
        return False

    zarr_format = zarr.config.get("default_zarr_format")
    use_consolidated = zarr_format == ZarrFormat.V2
    storage_options = _normalize_storage_options(input_path)

    zarr_group = zarr_open_group(
        input_path.as_posix(),
        mode="r",
        storage_options=storage_options,
        use_consolidated=use_consolidated,
    )

    attrs = dict(zarr_group.attrs)
    attributes = attrs.get("attributes")
    if not isinstance(attributes, dict) or "defaultVariableName" not in attributes:
        return False
    default_variable_name = attributes["defaultVariableName"]
    if default_variable_name not in zarr_group or "headers" not in zarr_group or "trace_mask" not in zarr_group:
        return False

    data_array = zarr_group[default_variable_name]
    if _has_unsupported_cf_coding(data_array):
        return False

    layout = ShardLayout.from_array(data_array)
    if layout is None:
        return False

    if "segy_file_header" not in zarr_group:
        msg = (
            "MDIO does not contain SEG-Y file headers to write to output. "
            "Call mdio.update_segy_file_headers(...) to add textHeader and binaryHeader."
        )
        raise MDIOMissingVariableError(msg)

    # Validate header projection up front before touching output_path.
    header_array = zarr_group["headers"]
    project_headers_array(np.empty((0,), dtype=header_array.dtype), segy_spec)

    trace_mask = np.asarray(zarr_group["trace_mask"][:], dtype=bool)
    if selection_mask is not None:
        sel = np.asarray(selection_mask, dtype=bool)
        if trace_mask.shape != sel.shape:
            msg = "Selection mask and trace mask shapes do not match."
            raise ValueError(msg)
        live_mask = trace_mask & sel
    else:
        live_mask = trace_mask

    total_live_traces = int(np.count_nonzero(live_mask))
    if total_live_traces == 0:
        msg = "No traces will be written out. Live mask is empty."
        raise ValueError(msg)

    file_header = zarr_group["segy_file_header"]
    text_header = _ensure_exportable_text_header(file_header.attrs["textHeader"])
    binary_header = _prepare_export_revision(segy_spec, dict(file_header.attrs["binaryHeader"]))
    factory = make_segy_factory(spec=segy_spec, binary_header=binary_header)

    text_header_bytes = factory.create_textual_header(text_header)
    binary_header_bytes = factory.create_binary_header(binary_header)
    base_offset = len(text_header_bytes) + len(binary_header_bytes)
    trace_byte_size = int(factory.spec.trace.itemsize)
    total_output_bytes = base_offset + total_live_traces * trace_byte_size

    local_output = output_path.path if output_path.protocol == "file" else os.fspath(output_path)
    with open(local_output, "wb") as fp:
        fp.write(text_header_bytes)
        fp.write(binary_header_bytes)
        fp.truncate(total_output_bytes)

    tasks = _build_shard_tasks(live_mask, layout.shard_shape[:-1])
    settings = MDIOSettings()
    n_samples = int(data_array.shape[-1])
    plan = _plan_export(layout, n_samples, len(tasks), settings.export_cpus)

    context = mp.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=plan.num_workers,
        mp_context=context,
        initializer=_export_worker_init,
        initargs=(
            input_path.as_posix(),
            storage_options,
            use_consolidated,
            default_variable_name,
            segy_spec,
            binary_header,
            local_output,
            base_offset,
            trace_byte_size,
            plan.blosc_threads,
        ),
    )

    traces_written = 0
    with executor:
        futures = [executor.submit(_export_shard_worker, task) for task in tasks]
        for fut in tqdm(as_completed(futures), total=plan.num_tasks, unit="shard", desc="Exporting shards"):
            traces_written += fut.result()

    if traces_written != total_live_traces:
        msg = f"Sharded export wrote {traces_written} traces, expected {total_live_traces}."
        raise RuntimeError(msg)

    return True
