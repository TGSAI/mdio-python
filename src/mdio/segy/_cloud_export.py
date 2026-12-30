"""Assemble bounded C-order SEG-Y windows for obstore's async multipart writer."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass
from typing import TYPE_CHECKING

from psutil import virtual_memory
from tqdm.auto import tqdm

from mdio.segy._obstore import get_obstore
from mdio.segy._obstore import get_obstore_loop
from mdio.segy._obstore import obstore_url
from mdio.segy._pool import WORKER_BASE_BYTES
from mdio.segy._pool import PoolPlan
from mdio.segy._pool import iter_pool

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from concurrent.futures import Future

    from obstore import AsyncWritableFile
    from obstore.store import ObjectStore
    from upath import UPath

    from mdio.segy._export_plan import _ExportTask
    from mdio.segy._export_plan import _ExportTaskPlanner
    from mdio.segy._pool import _MemorySnapshot

    type WriteAt = Callable[[bytes | memoryview, int], None]
    type EncodeColumn = Callable[[_ExportTask, WriteAt], int]

logger = logging.getLogger(__name__)

_BYTES_PER_CPU_BUDGET = 2 * 1024**3
_HOST_TOTAL_MEMORY_FRACTION = 0.80
_HOST_AVAILABLE_MEMORY_FRACTION = 0.85
_MIN_PART_BYTES = 16 * 1024**2
_MAX_UPLOAD_CONCURRENCY = 16
_MAX_UPLOAD_BUFFER_BYTES = 1024**3
_MIN_TARGET_WINDOW_BYTES = 512 * 1024**2


@dataclass(frozen=True, slots=True)
class _StoreLimits:
    """Multipart upload limits for one obstore backend scheme."""

    max_parts: int
    max_part_bytes: int
    max_object_bytes: int | None = None


_DEFAULT_STORE_LIMITS = _StoreLimits(max_parts=10_000, max_part_bytes=5 * 1024**3)
_STORE_LIMITS: dict[str, _StoreLimits] = {
    "gcs": _StoreLimits(max_parts=10_000, max_part_bytes=5 * 1024**3, max_object_bytes=5 * 1024**4),
    "azure": _StoreLimits(max_parts=50_000, max_part_bytes=4_000 * 1024**2),
}


@dataclass(frozen=True, slots=True)
class _CloudPlan:
    """Memory-bounded multipart, worker, and window sizing for one cloud export."""

    part_size: int
    upload_concurrency: int
    workers: int
    window_budget_bytes: int
    max_window_traces: int
    target_window_traces: int


class _SlabBuffer:
    """Fixed-size output window split into part-sized slabs freed as upload progresses."""

    __slots__ = ("_slab_size", "_slabs", "nbytes")

    def __init__(self, nbytes: int, slab_size: int) -> None:
        self.nbytes = nbytes
        self._slab_size = max(1, slab_size)
        self._slabs: list[bytearray | None] = [
            bytearray(min(self._slab_size, nbytes - offset)) for offset in range(0, nbytes, self._slab_size)
        ]

    def write_at(self, data: bytes | memoryview, offset: int) -> None:
        """Copy ``data`` into disjoint byte range ``[offset, offset + len(data))``."""
        view = memoryview(data)
        remaining = len(view)
        if offset < 0 or offset + remaining > self.nbytes:
            msg = f"Write range [{offset}, {offset + remaining}) exceeds window size {self.nbytes}."
            raise IndexError(msg)
        pos = 0
        while remaining:
            idx, start = divmod(offset, self._slab_size)
            slab = self._slabs[idx]
            if slab is None:
                msg = f"Window slab {idx} was already released."
                raise RuntimeError(msg)
            take = min(remaining, len(slab) - start)
            with memoryview(slab) as dst:
                dst[start : start + take] = view[pos : pos + take]
            offset += take
            pos += take
            remaining -= take

    def pop_slabs(self) -> Iterator[bytearray]:
        """Yield slabs in C order while dropping internal references immediately."""
        for idx in range(len(self._slabs)):
            slab = self._slabs[idx]
            self._slabs[idx] = None
            if slab is not None:
                yield slab


class _UploadBudget:
    """Track unreleased upload slab bytes so the next window starts as soon as RAM frees."""

    __slots__ = ("_cond", "_failed", "_limit", "_unreleased")

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._cond = threading.Condition()
        self._unreleased = 0
        self._failed = False

    def reserve(self, nbytes: int) -> None:
        """Account for a window buffer handed off to the async uploader."""
        with self._cond:
            self._unreleased += nbytes

    def release(self, nbytes: int) -> None:
        """Return freed slab bytes and wake any encoder waiting for window headroom."""
        with self._cond:
            self._unreleased = max(0, self._unreleased - nbytes)
            self._cond.notify_all()

    def fail(self) -> None:
        """Wake waiting encoders immediately if an upload fails."""
        with self._cond:
            self._failed = True
            self._cond.notify_all()

    def wait_for(self, needed: int) -> bool:
        """Wait until ``needed`` bytes fit alongside unreleased upload slabs; return ``False`` on upload failure."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._failed or self._unreleased == 0 or self._unreleased + needed <= self._limit
            )
            return not self._failed


def _store_limits(path: UPath) -> _StoreLimits:
    """Resolve multipart limits via obstore's own URL scheme parser."""
    obs = get_obstore()
    try:
        scheme = obs.parse_scheme(obstore_url(path.parent))
    except obs.exceptions.GenericError as exc:
        msg = f"Unsupported cloud SEG-Y destination {path}: {exc}"
        raise ValueError(msg) from exc
    if scheme == "http":
        msg = f"Destination {path} resolved to a generic HTTP store, which does not support multipart SEG-Y uploads."
        raise ValueError(msg)
    return _STORE_LIMITS.get(scheme, _DEFAULT_STORE_LIMITS)


def _part_size(max_bytes: int, *, limits: _StoreLimits = _DEFAULT_STORE_LIMITS) -> int:
    """Size equal non-final parts within store object, part-count, and part-size limits."""
    if limits.max_object_bytes is not None and max_bytes > limits.max_object_bytes:
        msg = (
            f"Expected SEG-Y size ({max_bytes} bytes) exceeds the destination store's "
            f"maximum object size ({limits.max_object_bytes} bytes)."
        )
        raise ValueError(msg)
    mib = 1024**2
    size = max(_MIN_PART_BYTES, math.ceil(max_bytes / (limits.max_parts * mib)) * mib)
    if size > limits.max_part_bytes:
        msg = (
            f"Expected SEG-Y size ({max_bytes} bytes) requires {size}-byte parts, "
            f"exceeding the store limit of {limits.max_part_bytes} bytes across {limits.max_parts} parts."
        )
        raise ValueError(msg)
    return size


def _upload_concurrency(budget: int, part_size: int) -> int:
    """Bound concurrent multipart uploads so buffers stay a small share of RAM."""
    upload_budget = max(2 * part_size, min(budget // 10, _MAX_UPLOAD_BUFFER_BYTES))
    return max(1, min(_MAX_UPLOAD_CONCURRENCY, upload_budget // part_size - 1))


def _host_memory_budget(memory: _MemorySnapshot) -> int:
    """Return usable host RAM budget from total and currently available memory."""
    return min(
        int(memory.total * _HOST_TOTAL_MEMORY_FRACTION),
        int(memory.available * _HOST_AVAILABLE_MEMORY_FRACTION),
    )


def _plan_cloud_resources(  # noqa: PLR0913
    expected_bytes: int,
    *,
    trace_bytes: int,
    worker_bytes: int,
    cpus: int,
    memory: _MemorySnapshot,
    index_cache_bytes: int,
    planning_bytes: int,
    limits: _StoreLimits = _DEFAULT_STORE_LIMITS,
) -> _CloudPlan:
    """Budget host RAM across upload buffers, encoder threads, and streaming trace windows."""
    requested_cpus = max(1, cpus)
    part_size = _part_size(expected_bytes, limits=limits)
    # Encoder threads share one Python process, so WORKER_BASE_BYTES is reserved once.
    thread_bytes = max(1, worker_bytes - WORKER_BASE_BYTES)
    base_reserve = WORKER_BASE_BYTES + index_cache_bytes + planning_bytes
    min_window_bytes = max(trace_bytes, min(expected_bytes, part_size))
    min_feasible = base_reserve + 2 * part_size + thread_bytes + min_window_bytes
    host_budget = _host_memory_budget(memory)
    if host_budget < min_feasible:
        msg = (
            f"Insufficient memory for cloud SEG-Y export: need at least {min_feasible} bytes "
            f"(part_size={part_size}, worker={thread_bytes}, window={min_window_bytes}), "
            f"but host memory budget is {host_budget} bytes."
        )
        raise MemoryError(msg)

    budget = min(host_budget, max(requested_cpus * _BYTES_PER_CPU_BUDGET, min_feasible))
    max_concurrency = max(1, (budget - base_reserve - thread_bytes - min_window_bytes) // part_size - 1)
    concurrency = min(_upload_concurrency(budget, part_size), max_concurrency)
    fixed_reserve = base_reserve + (concurrency + 1) * part_size
    usable = budget - fixed_reserve
    workers = max(
        1,
        min(
            requested_cpus,
            (usable // 3) // thread_bytes,
            (usable - min_window_bytes) // thread_bytes,
        ),
    )
    window_budget = usable - workers * thread_bytes
    max_window_traces = max(1, window_budget // trace_bytes)
    target_bytes = max(_MIN_TARGET_WINDOW_BYTES, 2 * concurrency * part_size)
    target_window_traces = max(1, min(max(1, max_window_traces // 2), max(1, target_bytes // trace_bytes)))
    return _CloudPlan(
        part_size=part_size,
        upload_concurrency=concurrency,
        workers=workers,
        window_budget_bytes=window_budget,
        max_window_traces=max_window_traces,
        target_window_traces=target_window_traces,
    )


async def _ensure_absent(store: ObjectStore, key: str, path: UPath) -> None:
    """Reject an existing key via async HEAD so async credential providers work."""
    obs = get_obstore()
    try:
        await obs.head_async(store, key)
    except (FileNotFoundError, obs.exceptions.NotFoundError):
        return
    msg = f"Refusing to overwrite existing SEG-Y object {path}."
    raise FileExistsError(msg)


def _open_writer(path: UPath, part_size: int, concurrency: int, loop: asyncio.AbstractEventLoop) -> AsyncWritableFile:
    obs = get_obstore()
    store = obs.store.from_url(obstore_url(path.parent), **path.storage_options)
    asyncio.run_coroutine_threadsafe(_ensure_absent(store, path.name, path), loop).result()
    writer: AsyncWritableFile = obs.open_writer_async(
        store, path.name, buffer_size=part_size, max_concurrency=concurrency
    )
    return writer


def _encode_window(  # noqa: PLR0913
    tasks: Iterator[_ExportTask],
    encode: EncodeColumn,
    plan: PoolPlan,
    count: int,
    trace_bytes: int,
    slab_size: int,
) -> _SlabBuffer:
    # Workers own disjoint byte ranges; _SlabBuffer rejects out-of-bounds writes.
    buffer = _SlabBuffer(count * trace_bytes, slab_size)

    def run(task: _ExportTask) -> int:
        return encode(task, buffer.write_at)

    pool = ThreadPoolExecutor(max_workers=plan.num_workers)
    written = sum(iter_pool(pool, run, tasks, plan))
    if written != count:
        msg = f"Streaming export wrote {written} traces, expected {count}."
        raise RuntimeError(msg)
    return buffer


async def _upload_window(
    writer: AsyncWritableFile,
    buffer: _SlabBuffer,
    budget: _UploadBudget,
    *,
    prefix: bytes | None = None,
) -> None:
    """Submit slabs sequentially to ``obstore`` and release each slab as soon as it is queued."""
    try:
        if prefix:
            written = await writer.write(prefix)
            if written != len(prefix):
                msg = f"Short SEG-Y multipart write: expected {len(prefix)} bytes, wrote {written}."
                raise OSError(msg)
        for slab in buffer.pop_slabs():
            size = len(slab)
            written = await writer.write(slab)
            del slab
            if written != size:
                msg = f"Short SEG-Y multipart write: expected {size} bytes, wrote {written}."
                raise OSError(msg)
            budget.release(size)
    except BaseException:
        budget.fail()
        raise


async def _close_writer(writer: AsyncWritableFile) -> None:
    """Commit the multipart upload inside the obstore event loop."""
    await writer.close()


def _warn_if_window_splits_slab(planner: _ExportTaskPlanner, max_window_traces: int) -> None:
    """Log when host memory forces windows smaller than one inner-chunk slab."""
    shape = tuple(int(s) for s in planner.trace_mask.shape)
    if not shape or not all(shape):
        return
    inner = planner.inner_block or planner.spatial_block
    first = next((i for i, (u, n) in enumerate(zip(inner, shape, strict=True)) if min(u, n) > 1), len(shape) - 1)
    slab_traces = min(inner[first], shape[first]) * math.prod(shape[first + 1 :])
    if max_window_traces < slab_traces:
        logger.warning(
            "Cloud export memory budget holds %d traces per window, smaller than one %d-trace chunk slab; "
            "chunks may be read multiple times.",
            max_window_traces,
            slab_traces,
        )


def _expected_cloud_bytes(  # noqa: PLR0913
    header_bytes: int,
    planner: _ExportTaskPlanner,
    trace_bytes: int,
    limits: _StoreLimits,
    *,
    memory: _MemorySnapshot,
    planning_reserve_bytes: int,
) -> tuple[int, int | None]:
    """Return ``(sizing_bytes, exact_expected_bytes)``, precounting live traces only on huge grids."""
    max_bytes = header_bytes + math.prod(planner.trace_mask.shape) * trace_bytes
    if max_bytes <= _MIN_PART_BYTES * limits.max_parts and (
        limits.max_object_bytes is None or max_bytes <= limits.max_object_bytes
    ):
        return max_bytes, None
    host_budget = _host_memory_budget(memory)
    if host_budget < planning_reserve_bytes:
        msg = (
            f"Insufficient memory for cloud SEG-Y export planning: need at least {planning_reserve_bytes} bytes, "
            f"but host memory budget is {host_budget} bytes."
        )
        raise MemoryError(msg)
    live_traces = planner.count_live_traces()
    if live_traces == 0:
        msg = "No traces will be written out. Live mask is empty."
        raise ValueError(msg)
    exact = header_bytes + live_traces * trace_bytes
    return exact, exact


def stream_cloud_segy(  # noqa: PLR0913
    output: UPath,
    header: bytes,
    planner: _ExportTaskPlanner,
    encode: EncodeColumn,
    *,
    trace_bytes: int,
    worker_bytes: int,
    cpus: int,
    index_cache_bytes: int = 0,
) -> int:
    """Write one cloud SEG-Y object without local staging or sharing a writer across workers.

    Args:
        output: Remote object key including native storage options.
        header: Serialized textual and binary file headers.
        planner: Source of contiguous windows of live traces.
        encode: Column encoder accepting a window-relative write callback.
        trace_bytes: Size of one serialized trace including its header.
        worker_bytes: Estimated peak memory per column encoder.
        cpus: Maximum number of concurrent encoders.
        index_cache_bytes: Memory budget reserved for cached shard indices.

    Returns:
        Total bytes submitted to the completed writer.

    Raises:
        ValueError: If there are no live traces.
        RuntimeError: If the trace count changed after multipart sizing.
    """
    limits = _store_limits(output)
    memory = virtual_memory()
    planning_bytes = planner.planning_memory_bytes()
    sizing_bytes, expected_bytes = _expected_cloud_bytes(
        len(header),
        planner,
        trace_bytes,
        limits,
        memory=memory,
        planning_reserve_bytes=WORKER_BASE_BYTES + index_cache_bytes + planning_bytes,
    )
    # iter_pool keeps up to 2 queued tasks per worker, each carrying a row_start array.
    effective_worker_bytes = worker_bytes + 2 * planner.max_task_cursor_bytes()
    cloud_plan = _plan_cloud_resources(
        sizing_bytes,
        trace_bytes=trace_bytes,
        worker_bytes=effective_worker_bytes,
        cpus=cpus,
        memory=memory,
        index_cache_bytes=index_cache_bytes,
        planning_bytes=planning_bytes,
        limits=limits,
    )
    _warn_if_window_splits_slab(planner, cloud_plan.max_window_traces)
    pool_plan = PoolPlan(cloud_plan.workers, None, "column", "Exporting trace columns")
    upload_budget = _UploadBudget(cloud_plan.window_budget_bytes)
    loop = get_obstore_loop()

    writer: AsyncWritableFile | None = None
    pending: Future[None] | None = None
    total = len(header)
    windows = planner.output_windows(
        cloud_plan.max_window_traces,
        target_traces=cloud_plan.target_window_traces,
    )

    try:
        with tqdm(
            total=expected_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Streaming SEG-Y to cloud",
            dynamic_ncols=True,
        ) as bar:
            for count, tasks in windows:
                need = count * trace_bytes
                prefix: bytes | None = None
                if writer is None:
                    writer = _open_writer(output, cloud_plan.part_size, cloud_plan.upload_concurrency, loop)
                    prefix = header
                    bar.update(len(header))
                elif pending is not None and (not upload_budget.wait_for(need) or pending.done()):
                    pending.result()

                buffer = _encode_window(tasks, encode, pool_plan, count, trace_bytes, cloud_plan.part_size)
                if pending is not None:
                    pending.result()
                upload_budget.reserve(buffer.nbytes)
                pending = asyncio.run_coroutine_threadsafe(
                    _upload_window(writer, buffer, upload_budget, prefix=prefix),
                    loop,
                )
                total += buffer.nbytes
                bar.update(buffer.nbytes)
                del buffer

        if writer is None or pending is None:
            msg = "No traces will be written out. Live mask is empty."
            raise ValueError(msg)
        pending.result()
        pending = None

        if expected_bytes is not None and total != expected_bytes:
            msg = f"SEG-Y byte count changed after multipart sizing: expected {expected_bytes}, got {total}."
            raise RuntimeError(msg)
        # close() publishes the object. Never call it on error; obstore has no explicit abort.
        asyncio.run_coroutine_threadsafe(_close_writer(writer), loop).result()
        return total
    finally:
        if pending is not None:
            pending.cancel()
            futures_wait([pending])
