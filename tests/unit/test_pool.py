"""Worker execution policy, ordering and cleanup."""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock
from unittest.mock import Mock

import pytest

import __main__
from mdio.segy import _pool
from mdio.segy._pool import PoolJob
from mdio.segy._pool import PoolPlan
from mdio.segy._pool import iter_pool


def test_stdin_skips_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Interactive sessions should not even attempt to serialize worker state."""
    monkeypatch.setattr(__main__, "__file__", "<stdin>", raising=False)
    monkeypatch.setattr(pickle, "Pickler", Mock(side_effect=AssertionError("unexpected pickle")))
    assert not _pool.can_spawn_pool(2, Mock())


@pytest.mark.parametrize("ordered", [False, True])
def test_thread_pool_limits_pending_work(*, ordered: bool) -> None:
    """Reading one result must not consume an arbitrarily long input iterable."""
    tasks = iter(range(1000))
    plan = PoolPlan(2, 1000, "shard", "Export", ordered=ordered)
    results = iter_pool(ThreadPoolExecutor(2), abs, tasks, plan)
    next(results)
    assert next(tasks) <= 4
    results.close()


def test_ordered_pool_preserves_submission_order() -> None:
    """The first task must be yielded first even when the second task unblocks it."""
    ready = Event()

    def delayed(x: int) -> int:
        if x == 0:
            assert ready.wait(timeout=5)
        else:
            ready.set()
        return x

    plan = PoolPlan(2, 4, "block", "Scan", ordered=True)
    assert list(iter_pool(ThreadPoolExecutor(2), delayed, range(4), plan)) == [0, 1, 2, 3]


def test_iterator_error_closes_pool() -> None:
    """The pool also owns cleanup if obtaining the first iterator fails."""
    tasks = MagicMock()
    tasks.__iter__.side_effect = ValueError("no input")
    executor = Mock()
    with pytest.raises(ValueError, match="no input"):
        list(iter_pool(executor, abs, tasks, PoolPlan(2, None, "block", "Scan")))
    executor.shutdown.assert_called_once_with(wait=True, cancel_futures=True)


def test_worker_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed pool must not replay potentially completed writes in-process."""
    monkeypatch.setattr(_pool, "can_spawn_pool", lambda *_args: True)
    monkeypatch.setattr(_pool, "ProcessPoolExecutor", Mock(side_effect=RuntimeError("bootstrapping failed")))
    fallback = Mock()
    job = PoolJob(1, int, pow)
    with pytest.raises(RuntimeError, match="bootstrapping failed"):
        list(_pool.iter_tasks(job, [1, 2], PoolPlan(2, 2, "shard", "Export"), local_state=fallback))
    fallback.assert_not_called()
