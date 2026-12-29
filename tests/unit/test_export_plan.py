"""Shard mask payloads and window sizing."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np

from mdio.segy._export_plan import _ExportTaskPlanner

if TYPE_CHECKING:
    import pytest


def test_shard_masks_and_oversized_window_warning(caplog: pytest.LogCaptureFixture) -> None:
    """A window spanning two rows can't shrink further; warn once and preserve edge masks."""
    live = np.ones((5, 7), dtype=bool)
    selected = live.copy()
    selected[1, 3] = False
    selected[2:4] = False
    live[-1, -1] = False
    expected = live & selected
    planner = _ExportTaskPlanner(live, selected, (2, 3), window_bytes=10)
    tasks = list(planner)
    assert sum(task.live_traces for task in tasks) == expected.sum()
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
    list(_ExportTaskPlanner(live, selected, (2, 3), window_bytes=14))
    assert not caplog.records


def test_planning_streams_mask_windows() -> None:
    """The first shard is usable before reading or packing later windows."""
    live = np.ones((8, 8), dtype=bool)
    mask = Mock(shape=live.shape, chunks=(2, 2))
    mask.__getitem__ = Mock(side_effect=live.__getitem__)
    planner = _ExportTaskPlanner(mask, None, (2, 2), window_bytes=16)
    tasks = iter(planner)
    first = next(tasks)
    assert first.spatial_index == (0, 0)
    mask.__getitem__.assert_called_once_with((slice(0, 2), slice(0, 8)))
    remaining = list(tasks)
    assert len(remaining) == 15
    assert first.live_traces + sum(task.live_traces for task in remaining) == live.size
