"""Shared worker-pool planning, threading, and spawn-execution utilities for SEG-Y I/O."""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import pickle
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol
from typing import cast

import numcodecs.blosc
from tqdm.auto import tqdm
from zarr.core.config import config as zarr_config

import __main__

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Iterator
    from concurrent.futures import Executor

logger = logging.getLogger(__name__)

# Memory estimation constants for bounding sharded worker concurrency against host RAM.
WORKER_BASE_BYTES = 256 * 1024**2
TRACE_HEADER_BYTES = 240
WORKER_MEMORY_TOTAL_FRACTION = 0.75
WORKER_MEMORY_AVAILABLE_FRACTION = 0.9
# Cap per-worker C-Blosc thread count when spare CPU cores are assigned to RAM-throttled workers.
MAX_BLOSC_THREADS_PER_WORKER = 4


class _MemorySnapshot(Protocol):
    """Minimal subset of ``psutil.virtual_memory()`` attributes used for RAM budgeting."""

    @property
    def total(self) -> int: ...

    @property
    def available(self) -> int: ...


def memory_bounded_worker_count(
    requested_workers: int,
    worker_bytes: int,
    *,
    memory: _MemorySnapshot,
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


class _Discard:
    """Check picklability without retaining a serialized copy of the compressed grid."""

    def write(self, data: bytes) -> int:
        return len(data)


def can_spawn_pool(num_workers: int, *picklable_args: object) -> bool:
    """Return True when spawning worker processes via stdlib ``spawn`` is appropriate and safe."""
    if num_workers <= 1:
        return False
    if mp.current_process().daemon:
        logger.debug("Current process is daemonic; running tasks sequentially in-process.")
        return False
    main_file = getattr(__main__, "__file__", None)
    if not main_file or str(main_file).startswith("<"):
        logger.debug("No importable __main__ file (%r); running tasks sequentially in-process.", main_file)
        return False
    try:
        pickle.Pickler(_Discard()).dump(picklable_args)
    except (pickle.PicklingError, TypeError, AttributeError) as exc:
        logger.warning(
            "Worker arguments are not picklable (%s); running tasks sequentially in-process.",
            exc,
        )
        return False
    return True


@dataclass(frozen=True, slots=True)
class PoolJob[C, S, T, R]:
    """Configuration, per-worker state builder and task function for either execution mode."""

    config: C
    build_state: Callable[[C], S]
    run: Callable[[S, T], R]


@dataclass(frozen=True, slots=True)
class PoolPlan:
    """Concurrency, result ordering and progress display for one task stream."""

    num_workers: int
    total: int | None
    unit: str
    desc: str
    ordered: bool = False
    progress_bar: bool = True
    blosc_threads: int | None = None


_worker: Callable[[Any], object] | None = None


def _init_worker[C, S, T, R](job: PoolJob[C, S, T, R], blosc_threads: int | None) -> None:
    global _worker  # noqa: PLW0603
    if blosc_threads is not None:
        configure_worker_threading(blosc_threads)

    # Open on the first task so initialization failures retain their original exception.
    @cache
    def state() -> S:
        return job.build_state(job.config)

    def run(task: T) -> R:
        return job.run(state(), task)

    _worker = run


def _run_task(task: object) -> object:
    if _worker is None:
        msg = "SEG-Y worker not initialized."
        raise RuntimeError(msg)
    return _worker(task)


def iter_tasks[C, S, T, R](
    job: PoolJob[C, S, T, R],
    tasks: Iterable[T],
    plan: PoolPlan,
    *,
    local_state: Callable[[], S] | None = None,
) -> Iterator[R]:
    """Choose execution once before submitting work; never replay partially completed writes."""
    with tqdm(
        total=plan.total, unit=plan.unit, desc=plan.desc, dynamic_ncols=True, disable=not plan.progress_bar
    ) as bar:
        if can_spawn_pool(plan.num_workers, job):
            executor = ProcessPoolExecutor(
                max_workers=plan.num_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(job, plan.blosc_threads),
            )
            # The initializer binds this process entrypoint to the job's concrete task/result types.
            worker = cast("Callable[[T], R]", _run_task)
            for result in iter_pool(executor, worker, tasks, plan):
                bar.update()
                yield result
        else:
            state = local_state() if local_state is not None else job.build_state(job.config)
            for task in tasks:
                result = job.run(state, task)
                bar.update()
                yield result


def iter_pool[T, R](
    executor: Executor,
    worker: Callable[[T], R],
    tasks: Iterable[T],
    plan: PoolPlan,
) -> Generator[R]:
    """Own a thread or process pool, bounding submissions and cancelling queued work on error."""
    try:
        task_iter = iter(tasks)
        # Dict insertion order preserves header scan order without buffering the entire input.
        initial = itertools.islice(task_iter, plan.num_workers * 2)
        pending = dict.fromkeys(executor.submit(worker, task) for task in initial)
        while pending:
            done = (next(iter(pending)),) if plan.ordered else futures_wait(pending, return_when=FIRST_COMPLETED).done
            for future in done:
                del pending[future]
                yield future.result()
                try:
                    task = next(task_iter)
                except StopIteration:
                    continue
                pending[executor.submit(worker, task)] = None
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
