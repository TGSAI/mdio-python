"""Shard mask payloads, window sizing, and execution policy."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from mdio.segy import _shard_exporter
from mdio.segy._export_plan import _plan_live_mask_and_tasks
from mdio.segy._pool import iter_pool


def test_shard_masks_and_oversized_window_warning(caplog: pytest.LogCaptureFixture) -> None:
    """A window spanning two rows can't shrink further; warn once and preserve edge masks."""
    live = np.ones((5, 7), dtype=bool)
    selected = live.copy()
    selected[1, 3] = False
    selected[2:4] = False
    live[-1, -1] = False
    expected = live & selected
    tasks, count = _plan_live_mask_and_tasks(live, selected, (2, 3), window_bytes=10)
    assert count == expected.sum()
    assert len(caplog.records) == 1
    assert "14 bytes, exceeding the 10-byte target" in caplog.text
    for task in tasks:
        actual = task.unpack_mask()
        np.testing.assert_array_equal(actual, expected[task.spatial_slices])
        if actual.all():
            assert task.packed_mask is None
        else:
            assert task.packed_mask is not None
            assert len(task.packed_mask) == 1

    caplog.clear()
    _plan_live_mask_and_tasks(live, selected, (2, 3), window_bytes=14)
    assert not caplog.records


def test_stdin_skips_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select threads before submitting work when the interpreter cannot reopen main."""
    monkeypatch.setattr(_shard_exporter.__main__, "__file__", "<stdin>", raising=False)
    serialize = Mock(side_effect=AssertionError("stdin should be detected before attempting to pickle"))
    monkeypatch.setattr(_shard_exporter.pickle, "dumps", serialize)
    assert not _shard_exporter._can_spawn_workers(_shard_exporter._ExportPlan(2, 2, 1), Mock())


def test_thread_pool_limits_pending_work() -> None:
    """Reading one result must not consume an arbitrarily long input iterable."""
    tasks = iter(range(1000))
    results = iter_pool(ThreadPoolExecutor(2), abs, tasks, num_workers=2, total=1000, unit="shard", desc="Export")
    next(results)
    assert next(tasks) <= 64
    results.close()


def test_worker_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception mentioning spawn must not replay partially completed output through threads."""
    monkeypatch.setattr(_shard_exporter, "_can_spawn_workers", lambda *_: True)
    failed = Mock(side_effect=RuntimeError("bootstrapping failed"))
    monkeypatch.setattr(_shard_exporter, "iter_spawn_pool", failed)
    fallback = Mock()
    monkeypatch.setattr(_shard_exporter, "_run_in_process_tasks", fallback)
    with pytest.raises(RuntimeError, match="bootstrapping failed"):
        _shard_exporter._run_export_tasks(_shard_exporter._ExportPlan(2, 2, 1), [Mock(), Mock()], Mock())
    fallback.assert_not_called()
