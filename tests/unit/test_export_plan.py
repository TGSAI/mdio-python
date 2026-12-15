"""Shard mask payloads and window sizing."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import dask.array as da
import numpy as np
import zarr
from dask.delayed import delayed

from mdio.segy._export_plan import _ShardTaskPlanner

if TYPE_CHECKING:
    from typing import Any

    import pytest


def test_shard_masks_and_oversized_window_warning(caplog: pytest.LogCaptureFixture) -> None:
    """A window spanning two rows can't shrink further; warn once and preserve edge masks."""
    live = np.ones((5, 7), dtype=bool)
    selected = live.copy()
    selected[1, 3] = False
    selected[2:4] = False
    live[-1, -1] = False
    expected = live & selected
    planner = _ShardTaskPlanner(live, selected, (2, 3), window_bytes=10)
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
    list(_ShardTaskPlanner(live, selected, (2, 3), window_bytes=14))
    assert not caplog.records


def test_planning_streams_mask_windows() -> None:
    """The first shard is usable before reading or packing later windows."""
    live = np.ones((8, 8), dtype=bool)
    mask = Mock(shape=live.shape, chunks=(2, 2))
    mask.__getitem__ = Mock(side_effect=live.__getitem__)
    planner = _ShardTaskPlanner(mask, None, (2, 2), window_bytes=16)
    tasks = iter(planner)
    first = next(tasks)
    assert first.shard_spatial == (0, 0)
    mask.__getitem__.assert_called_once_with((slice(0, 2), slice(0, 8)))
    remaining = list(tasks)
    assert len(remaining) == 15
    assert first.live_traces + sum(task.live_traces for task in remaining) == live.size


def test_lazy_dask_selection_evaluated_once_across_windows() -> None:
    """A Dask chunk spanning multiple planning windows must execute only once."""
    live = np.ones((4, 4), dtype=bool)
    upper = np.zeros((4, 4), dtype=bool)
    upper[:2] = True
    evaluations = 0

    def selection() -> np.ndarray:
        nonlocal evaluations
        evaluations += 1
        return upper if evaluations == 1 else ~upper

    lazy = da.from_delayed(delayed(selection)(), shape=live.shape, dtype=bool)  # type: ignore[no-untyped-call]
    tasks = list(_ShardTaskPlanner(live, lazy, (2, 2), window_bytes=8))
    assert evaluations == 1
    assert sum(task.live_traces for task in tasks) == 8
    assert [task.shard_spatial for task in tasks] == [(0, 0), (0, 1)]
    for task in tasks:
        np.testing.assert_array_equal(task.unpack_mask(), upper[task.spatial_slices])


def test_zarr_selection_mask_streams_window_by_window() -> None:
    """Native Zarr selection masks stay windowed and preserve nonzero integer semantics."""
    live = np.ones((4, 4), dtype=bool)
    raw = np.array([[0, 2, 1, 255], [0, 0, 4, 0], [0, 0, 0, 0], [2, 0, 0, 1]], dtype=np.uint8)
    zarr_mask = zarr.create_array(store={}, data=raw, chunks=(2, 2))
    reads: list[tuple[slice, ...]] = []
    real_getitem = zarr.Array.__getitem__

    def spy_getitem(self: zarr.Array[Any], key: tuple[slice, ...]) -> object:
        if self is zarr_mask:
            reads.append(key)
        return real_getitem(self, key)

    with (
        patch.object(zarr.Array, "__array__", side_effect=AssertionError("eager mask conversion")),
        patch.object(zarr.Array, "__getitem__", spy_getitem),
    ):
        tasks = iter(_ShardTaskPlanner(live, zarr_mask, (2, 2), window_bytes=8))
        first = next(tasks)
        assert reads == [(slice(0, 2), slice(0, 4))]
        all_tasks = [first, *tasks]

    assert reads == [(slice(0, 2), slice(0, 4)), (slice(2, 4), slice(0, 4))]
    assert sum(task.live_traces for task in all_tasks) == int(np.count_nonzero(raw))
    for task in all_tasks:
        np.testing.assert_array_equal(task.unpack_mask(), raw[task.spatial_slices] != 0)
