"""Shared worker-pool planning, threading, and spawn-execution utilities for SEG-Y I/O."""

from __future__ import annotations

import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar

import numcodecs.blosc
from tqdm.auto import tqdm
from zarr.core.config import config as zarr_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

# Memory estimation constants for bounding sharded worker concurrency against host RAM.
WORKER_BASE_BYTES = 256 * 1024**2
TRACE_HEADER_BYTES = 240
WORKER_MEMORY_TOTAL_FRACTION = 0.75
WORKER_MEMORY_AVAILABLE_FRACTION = 0.9
# Cap per-worker C-Blosc thread count when spare CPU cores are assigned to RAM-throttled workers.
MAX_BLOSC_THREADS_PER_WORKER = 4

_T = TypeVar("_T")
_R = TypeVar("_R")


def memory_bounded_worker_count(
    requested_workers: int,
    worker_bytes: int,
    *,
    memory: Any,
    label: str,
) -> int:
    """Bound worker processes so their estimated resident memory fits on the host.

    Args:
        requested_workers: Upper bound on workers before applying host RAM constraints.
        worker_bytes: Estimated peak resident bytes per worker process.
        memory: Host virtual memory snapshot (from ``psutil.virtual_memory()``).
        label: Short human-readable workload label used in warning logs.

    Returns:
        Worker process count in ``[1, max(1, requested_workers)]``.
    """
    budget = min(
        int(memory.total * WORKER_MEMORY_TOTAL_FRACTION),
        int(memory.available * WORKER_MEMORY_AVAILABLE_FRACTION),
    )
    worker_count = max(1, min(requested_workers, budget // max(1, worker_bytes)))
    if worker_count < requested_workers:
        logger.warning(
            "Reduced %s workers from %s to %s to keep estimated memory within %s bytes.",
            label,
            requested_workers,
            worker_count,
            budget,
        )
    return worker_count


def blosc_threads_per_worker(total_cpus: int, num_workers: int) -> int:
    """Assign spare CPU cores to C-Blosc compression without exceeding ``total_cpus``."""
    return min(MAX_BLOSC_THREADS_PER_WORKER, max(1, total_cpus // max(1, num_workers)))


def configure_worker_threading(blosc_threads: int) -> None:
    """Keep Zarr single-threaded and bound C-Blosc threads inside a worker process."""
    zarr_config.set({"threading.max_workers": 1})
    n_blosc = max(1, blosc_threads)
    numcodecs.blosc.use_threads = n_blosc > 1
    numcodecs.blosc.set_nthreads(n_blosc)


def iter_spawn_pool(  # noqa: PLR0913
    *,
    num_workers: int,
    initializer: Callable[..., None],
    initargs: tuple[Any, ...],
    worker: Callable[[_T], _R],
    tasks: Iterable[_T],
    total: int,
    unit: str,
    desc: str,
) -> Iterator[_R]:
    """Execute ``tasks`` across spawned workers, yielding completed results and cancelling on error."""
    # For Unix async writes with s3fs/fsspec & multiprocessing, use 'spawn' instead of default
    # 'fork' to avoid deadlocks on cloud stores. Slower but necessary. Default on Windows.
    context = mp.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=context,
        initializer=initializer,
        initargs=initargs,
    )
    try:
        futures = [executor.submit(worker, task) for task in tasks]
        for fut in tqdm(as_completed(futures), total=total, unit=unit, desc=desc):
            yield fut.result()
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
