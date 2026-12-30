"""Shard mask payloads, N-D cloud window planning, and upload buffering."""

from __future__ import annotations

import threading
import weakref
from importlib.util import find_spec
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest
from upath import UPath

from mdio.segy._cloud_export import _DEFAULT_STORE_LIMITS
from mdio.segy._cloud_export import _expected_cloud_bytes
from mdio.segy._cloud_export import _part_size
from mdio.segy._cloud_export import _plan_cloud_resources
from mdio.segy._cloud_export import _SlabBuffer
from mdio.segy._cloud_export import _store_limits
from mdio.segy._cloud_export import _UploadBudget
from mdio.segy._export_plan import _ExportTaskPlanner

if TYPE_CHECKING:
    from mdio.segy._export_plan import _ExportTask

_REQUIRES_OBSTORE = pytest.mark.skipif(find_spec("obstore") is None, reason="obstore not installed")


def _materialize_windows(
    grid: np.ndarray,
    mask: np.ndarray,
    planner: _ExportTaskPlanner,
    max_traces: int,
    *,
    target_traces: int | None = None,
) -> tuple[list[int], list[list[_ExportTask]]]:
    result: list[int] = []
    window_tasks: list[list[_ExportTask]] = []
    for count, tasks in planner.output_windows(max_traces, target_traces=target_traces):
        assert 0 < count <= max_traces
        collected = list(tasks)
        window_tasks.append(collected)
        window = np.full(count, -1)
        for task in collected:
            assert all(s.start % n == 0 for s, n in zip(task.spatial_slices, planner.spatial_block, strict=True))
            live = task.unpack_mask()
            for row in np.ndindex(task.row_start.shape):
                start = task.row_start[row]
                values = grid[task.spatial_slices][row][live[row]]
                window[start : start + len(values)] = values
        result.extend(window.tolist())
    np.testing.assert_array_equal(result, grid[mask])
    return result, window_tasks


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


def test_count_live_traces_uses_mask_window_bytes() -> None:
    """count_live_traces streams bounded mask tiles independent of sample shard alignment."""
    live = np.ones((8, 8), dtype=bool)
    live[3, 4] = False
    mask = Mock(shape=live.shape, chunks=(2, 2))
    mask.__getitem__ = Mock(side_effect=live.__getitem__)
    # Even with an oversized shard block (8, 2), precount stays within window_bytes=16.
    planner = _ExportTaskPlanner(mask, None, (8, 2), window_bytes=16)
    assert planner.count_live_traces() == 63
    assert mask.__getitem__.call_count == 4


def test_cloud_window_offsets_and_storage_alignment() -> None:
    """Windows narrower than a row must still decode from the correct storage object."""
    grid = np.arange(5 * 7 * 11).reshape(5, 7, 11)
    mask = grid % 3 != 0
    block = (3, 4, 5)
    planner = _ExportTaskPlanner(mask, None, block)
    for capacity in (4, 25, 100):
        _materialize_windows(grid, mask, planner, capacity)


@pytest.mark.parametrize(
    ("shape", "inner", "shard"),
    [
        ((23,), (4,), (8,)),  # PostStack2D
        ((10, 9), (2, 3), (4, 6)),  # PostStack3D sharded
        ((10, 9), (3, 3), (3, 3)),  # PostStack3D chunked
        ((4, 11), (1, 3), (1, 6)),  # SingleNodeContRecvrGathers (leading 1)
        ((5, 5, 6), (2, 2, 3), (4, 4, 3)),  # Cdp3D
        ((5, 3, 7), (2, 1, 3), (4, 1, 6)),  # StreamerShotGathers3D (interior 1)
        ((3, 3, 9), (1, 1, 4), (1, 2, 8)),  # ReceiverGathers3D (2 leading 1s)
        ((5, 5, 4, 2), (2, 2, 2, 1), (4, 4, 2, 1)),  # CocaGathers3D (trailing 1)
        ((2, 5, 3, 5), (1, 2, 1, 2), (1, 4, 2, 4)),  # ShotReceiverLineGathers3D
        ((2, 2, 5, 2, 5), (1, 1, 2, 1, 2), (1, 1, 4, 1, 4)),  # StreamerFieldRecords3D
        ((2, 2, 3, 2, 7), (1, 1, 1, 1, 3), (1, 1, 2, 1, 6)),  # ObnReceiverGathers3D
    ],
)
def test_cloud_windows_generalize_across_canonical_geometries(
    shape: tuple[int, ...],
    inner: tuple[int, ...],
    shard: tuple[int, ...],
) -> None:
    """Every template geometry preserves C order and visits each inner chunk once when a slab fits."""
    rng = np.random.default_rng(sum(shape) + len(shape))
    grid = np.arange(int(np.prod(shape))).reshape(shape)
    mask = rng.random(shape) > 0.35
    if not mask.any():
        mask.flat[0] = True

    # Find the smallest C-order inner-chunk slab size across this geometry.
    first_nonunit = next(
        (i for i, (u, n) in enumerate(zip(inner, shape, strict=True)) if min(u, n) > 1), len(shape) - 1
    )
    slab_traces = min(inner[first_nonunit], shape[first_nonunit]) * int(np.prod(shape[first_nonunit + 1 :]))
    max_traces = max(1, slab_traces)
    target_traces = max(1, max_traces // 2)

    planner = _ExportTaskPlanner(mask, None, shard, inner_block=inner, window_bytes=max(32, mask.nbytes // 2))
    _, window_tasks = _materialize_windows(grid, mask, planner, max_traces, target_traces=target_traces)

    # Verify zero inner-chunk rereads: each live inner chunk coordinate appears in at most one window.
    seen_chunks: set[tuple[int, ...]] = set()
    for tasks in window_tasks:
        window_chunks: set[tuple[int, ...]] = set()
        for task in tasks:
            live = task.unpack_mask()
            for idx in np.argwhere(live):
                global_coord = tuple(s.start + int(i) for s, i in zip(task.spatial_slices, idx, strict=True))
                chunk_coord = tuple(g // c for g, c in zip(global_coord, inner, strict=True))
                window_chunks.add(chunk_coord)
        assert seen_chunks.isdisjoint(window_chunks)
        seen_chunks.update(window_chunks)


def test_cloud_windows_balanced_split_when_slab_exceeds_budget() -> None:
    """An oversized inner slab splits evenly instead of leaving a tiny tail window."""
    grid = np.arange(16 * 10).reshape(16, 10)
    mask = np.ones((16, 10), dtype=bool)
    planner = _ExportTaskPlanner(mask, None, (16, 10), inner_block=(16, 10))
    # 160 traces with max_traces=120 -> 2 balanced windows of 80 each instead of 120 + 40.
    counts = [count for count, _ in planner.output_windows(120, target_traces=60)]
    assert counts == [80, 80]
    _materialize_windows(grid, mask, planner, 120, target_traces=60)


def test_cloud_windows_unit_chunk_1d_and_trailing_one() -> None:
    """1-D unit-chunk and narrow multi-axis trailing-1 masks plan with exact C-order offsets and no duplicate blocks."""
    grid_1d = np.arange(37)
    mask_1d = grid_1d % 2 == 0
    _materialize_windows(
        grid_1d, mask_1d, _ExportTaskPlanner(mask_1d, None, (4,), inner_block=(1,)), 5, target_traces=3
    )

    grid_2d = np.arange(25).reshape(25, 1)
    mask_2d = grid_2d % 3 != 1
    _materialize_windows(
        grid_2d, mask_2d, _ExportTaskPlanner(mask_2d, None, (4, 1), inner_block=(1, 1)), 6, target_traces=4
    )

    # Multi-axis narrow mask where axis 0 fits in one spatial block while row cursors exceed window_bytes.
    grid_3d = np.arange(2 * 32 * 1).reshape(2, 32, 1)
    mask_3d = grid_3d % 5 != 0
    planner_3d = _ExportTaskPlanner(mask_3d, None, (2, 4, 1), inner_block=(2, 4, 1), window_bytes=64)
    _, window_tasks = _materialize_windows(grid_3d, mask_3d, planner_3d, 64, target_traces=64)
    # Single window covering the full grid must visit each (0, j, 0) spatial block at most once.
    assert len(window_tasks) == 1
    seen = [task.spatial_index for task in window_tasks[0]]
    assert len(seen) == len(set(seen))


def test_cloud_windows_emit_and_release_oversized_sparse_tiles_before_next_read() -> None:
    """An oversized sparse tile must emit and release its buffer before the next tile is fetched."""

    class _TrackedArray(np.ndarray):
        pass

    live = np.zeros((8, 8), dtype=bool)
    live[1, 2] = True
    live[6, 5] = True
    reads: list[tuple[slice, ...]] = []
    tile_refs: list[weakref.ref[np.ndarray]] = []
    first_alive_on_second_read: list[bool] = []

    def read_tile(window: tuple[slice, ...]) -> np.ndarray:
        if tile_refs:
            first_alive_on_second_read.append(tile_refs[0]() is not None)
        reads.append(window)
        src = live[window]
        tile = _TrackedArray(src.shape, dtype=bool)
        tile[:] = src
        assert tile.base is None
        tile_refs.append(weakref.ref(tile))
        return tile

    mask = Mock(shape=live.shape, chunks=None)
    mask.__getitem__ = Mock(side_effect=read_tile)
    # Each (4, 8) aligned tile is 32 bytes (> window_bytes=16) with only 1 live trace (< goal=10).
    planner = _ExportTaskPlanner(mask, None, (4, 2), inner_block=(4, 2), window_bytes=16)
    windows = planner.output_windows(max_traces=20, target_traces=10)

    count1, tasks1 = next(windows)
    assert count1 == 1
    assert len(reads) == 1  # Tile 1 emitted immediately without reading Tile 2.
    assert sum(task.live_traces for task in tasks1) == 1
    del tasks1

    count2, tasks2 = next(windows)
    assert count2 == 1
    assert len(reads) == 2
    assert first_alive_on_second_read == [False]  # Tile 1 was freed before Tile 2 was read.
    assert sum(task.live_traces for task in tasks2) == 1
    with pytest.raises(StopIteration):
        next(windows)


def test_multi_chunk_mask_window_reads_chunks_sequentially_and_precount_checks_budget() -> None:
    """Overlapping chunk decodes exceeding window_bytes read chunk-by-chunk, and precount rejects infeasible RAM."""
    live = np.zeros((4, 12), dtype=bool)
    live[0, 1] = True
    live[3, 10] = True
    reads: list[tuple[slice, ...]] = []

    def read_slice(window: tuple[slice, ...]) -> np.ndarray:
        reads.append(window)
        return live[window]

    # Each (4, 4) chunk is 16 bytes; a (1, 12) precount window spans 3 chunks (48 > window_bytes=12).
    mask = Mock(shape=live.shape, chunks=(4, 4))
    mask.__getitem__ = Mock(side_effect=read_slice)
    planner = _ExportTaskPlanner(mask, None, (2, 4), window_bytes=12)
    assert planner.count_live_traces() == 2
    assert len(reads) > 4
    # Every read must stay within a single (4, 4) chunk along axis 1.
    assert all((w[1].stop - 1) // 4 == w[1].start // 4 for w in reads)
    assert planner.planning_memory_bytes() >= 16

    # Huge grid precount must fail before calling count_live_traces() when host RAM cannot fit planning_bytes.
    huge_mask = Mock(shape=(16_384, 163_840), chunks=(16_384, 16_384))
    huge_mask.__getitem__ = Mock(side_effect=AssertionError("count_live_traces should not read mask"))
    huge_planner = _ExportTaskPlanner(huge_mask, None, (16, 16))
    with pytest.raises(MemoryError, match="Insufficient memory"):
        _expected_cloud_bytes(
            3600,
            huge_planner,
            trace_bytes=1024,
            limits=_DEFAULT_STORE_LIMITS,
            memory=SimpleNamespace(total=512 * 1024**2, available=400 * 1024**2),
            planning_reserve_bytes=256 * 1024**2 + huge_planner.planning_memory_bytes(),
        )

    # Padded chunks exceeding array shape still budget full declared chunk size (Zarr decodes full chunks).
    padded_mask = Mock(shape=(1024, 65_536), chunks=(16_384, 65_536))
    padded_planner = _ExportTaskPlanner(padded_mask, None, (16, 16))
    assert padded_planner.planning_memory_bytes() >= 1024**3


@_REQUIRES_OBSTORE
def test_multipart_size_scales_with_output() -> None:
    """Multipart sizing delegates provider classification to obstore and enforces store limits."""
    size = 3 * 1024**4
    assert _part_size(1) >= 5 * 1024**2
    assert _part_size(size) * 10_000 >= size

    # S3 keys containing '.blob.core.' still resolve to S3 limits, not Azure.
    s3_limits = _store_limits(UPath("s3://bucket/survey.blob.core.sgy"))
    assert s3_limits.max_parts == 10_000

    # Azure schemes including DFS and Fabric HTTPS endpoints resolve to Azure limits.
    for az_url in (
        "az://container/out.sgy",
        "https://acct.dfs.core.windows.net/container/out.sgy",
        "https://onelake.dfs.fabric.microsoft.com/ws/out.sgy",
    ):
        az_limits = _store_limits(UPath(az_url))
        assert az_limits.max_parts == 50_000
        assert _part_size(40 * 1024**4, limits=az_limits) <= az_limits.max_part_bytes

    # GCS 5 TiB object limit is enforced upfront.
    gcs_limits = _store_limits(UPath("gs://bucket/out.sgy"))
    with pytest.raises(ValueError, match="maximum object size"):
        _part_size(6 * 1024**4, limits=gcs_limits)

    with pytest.raises(ValueError, match="exceeding the store limit"):
        _part_size(60 * 1024**4)


def test_cloud_resource_plan_respects_cpu_and_host_memory_bounds() -> None:
    """Budget follows ~2 GiB/CPU capped by host RAM, bounds upload buffers, and rejects infeasible hosts."""
    gib = 1024**3
    mib = 1024**2
    # 16 vCPU / 30.6 GiB host exporting 465 GiB.
    plan = _plan_cloud_resources(
        465 * gib,
        trace_bytes=13_576,
        worker_bytes=470 * mib,
        cpus=16,
        memory=SimpleNamespace(total=int(30.6 * gib), available=28 * gib),
        index_cache_bytes=32 * mib,
        planning_bytes=128 * mib,
    )
    assert plan.part_size == 48 * mib
    assert plan.upload_concurrency == 16
    assert plan.workers == 16
    assert 15 * gib <= plan.window_budget_bytes <= 22 * gib
    assert plan.target_window_traces <= plan.max_window_traces // 2

    # 96 CPU / 768 GiB host caps soft budget at 2 GiB/CPU (192 GiB).
    big = _plan_cloud_resources(
        465 * gib,
        trace_bytes=13_576,
        worker_bytes=470 * mib,
        cpus=96,
        memory=SimpleNamespace(total=768 * gib, available=700 * gib),
        index_cache_bytes=32 * mib,
        planning_bytes=128 * mib,
    )
    assert big.workers == 96
    assert big.window_budget_bytes <= 192 * gib

    # 1 CPU / 10 TiB on a 16 GiB host raises above the 2 GiB/CPU soft cap to stay feasible.
    single_cpu = _plan_cloud_resources(
        10 * 1024**4,
        trace_bytes=13_576,
        worker_bytes=470 * mib,
        cpus=1,
        memory=SimpleNamespace(total=16 * gib, available=14 * gib),
        index_cache_bytes=32 * mib,
        planning_bytes=128 * mib,
    )
    assert single_cpu.workers == 1
    assert single_cpu.window_budget_bytes >= single_cpu.part_size
    assert single_cpu.max_window_traces > 1

    # Host that cannot fit even minimum reserve + 1 worker + 1 part fails fast.
    with pytest.raises(MemoryError, match="Insufficient memory"):
        _plan_cloud_resources(
            465 * gib,
            trace_bytes=13_576,
            worker_bytes=470 * mib,
            cpus=4,
            memory=SimpleNamespace(total=16 * gib, available=600 * mib),
            index_cache_bytes=32 * mib,
            planning_bytes=128 * mib,
        )

    # Oversized aligned mask tile (2 GiB) or single-block cursor array (1 GiB) is budgeted upfront.
    huge_tile_planner = _ExportTaskPlanner(
        Mock(shape=(64, 4096, 8192), chunks=None), None, (64, 4, 8), inner_block=(64, 4, 8)
    )
    assert huge_tile_planner.planning_memory_bytes() >= 2 * gib
    with pytest.raises(MemoryError, match="Insufficient memory"):
        _plan_cloud_resources(
            gib,
            trace_bytes=13_576,
            worker_bytes=470 * mib,
            cpus=4,
            memory=SimpleNamespace(total=2 * gib, available=int(1.5 * gib)),
            index_cache_bytes=32 * mib,
            planning_bytes=huge_tile_planner.planning_memory_bytes(),
        )

    huge_block_planner = _ExportTaskPlanner(
        Mock(shape=(8192, 8192, 1), chunks=None), None, (8192, 8192, 1), inner_block=(8, 8, 1)
    )
    assert huge_block_planner.max_task_cursor_bytes() == 512 * mib
    assert huge_block_planner.planning_memory_bytes() >= gib


def test_slab_buffer_and_upload_budget() -> None:
    """_SlabBuffer handles cross-slab writes and releases slabs; _UploadBudget reports release vs failure."""
    buf = _SlabBuffer(10, slab_size=4)
    buf.write_at(b"abcd", 2)
    buf.write_at(b"01", 0)
    buf.write_at(b"efgh", 6)
    with pytest.raises(IndexError, match="exceeds window size"):
        buf.write_at(b"xy", 9)

    slabs = list(buf.pop_slabs())
    assert [bytes(s) for s in slabs] == [b"01ab", b"cdef", b"gh"]
    assert list(buf.pop_slabs()) == []

    budget = _UploadBudget(limit=10)
    budget.reserve(8)
    woke = threading.Event()
    wait_result: list[bool] = []

    def waiter() -> None:
        wait_result.append(budget.wait_for(5))
        woke.set()

    thread = threading.Thread(target=waiter)
    thread.start()
    budget.release(3)  # 5 remaining + 5 needed <= 10
    assert woke.wait(timeout=2.0)
    thread.join(timeout=2.0)
    assert wait_result == [True]

    budget_fail = _UploadBudget(limit=10)
    budget_fail.reserve(9)
    woke_fail = threading.Event()
    fail_result: list[bool] = []

    def fail_waiter() -> None:
        fail_result.append(budget_fail.wait_for(9))
        woke_fail.set()

    fail_thread = threading.Thread(target=fail_waiter)
    fail_thread.start()
    budget_fail.fail()
    assert woke_fail.wait(timeout=2.0)
    fail_thread.join(timeout=2.0)
    assert fail_result == [False]
