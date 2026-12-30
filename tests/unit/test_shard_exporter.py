"""Unit tests for streaming SEG-Y export planning, validation, and fallback gates."""

from __future__ import annotations

import asyncio
import logging
import os
import stat
from functools import partial
from importlib.util import find_spec
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from unittest.mock import patch

import numpy as np
import pytest
import zarr
from segy.schema import HeaderField
from segy.schema import ScalarType
from segy.standards import SegyStandard
from segy.standards import get_segy_standard
from upath import UPath
from zarr.codecs import GzipCodec
from zarr.codecs import ShardingCodec

from mdio import mdio_to_segy
from mdio import segy_to_mdio
from mdio.builder.template_registry import TemplateRegistry
from mdio.converters import mdio as mdio_converter
from mdio.converters.type_converter import to_numpy_dtype
from mdio.exceptions import MDIOMissingVariableError
from mdio.segy import _cloud_export
from mdio.segy import _shard_exporter
from mdio.segy import _shard_layout
from mdio.segy import _shard_reader
from mdio.segy._chunk_reader import chunk_read_buffer_bytes
from mdio.segy._export_plan import _ExportTaskPlanner
from mdio.segy._obstore import get_obstore
from mdio.segy._pool import WORKER_BASE_BYTES
from mdio.segy._shard_exporter import _export_worker_bytes
from mdio.segy._shard_exporter import _plan_export
from mdio.segy._shard_exporter import try_stream_to_segy
from mdio.segy._shard_layout import ChunkCodecSpec
from mdio.segy._shard_layout import ChunkLayout
from mdio.segy._shard_layout import ShardCodecSpec
from mdio.segy._shard_reader import ShardIndexCache
from mdio.segy.creation import staged_local_segy_path
from mdio.segy.utilities import build_mdio_header_type

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from segy.schema import SegySpec

_REQUIRES_OBSTORE = pytest.mark.skipif(find_spec("obstore") is None, reason="requires optional 'obstore' dependency")
_REQUIRES_PWRITE = pytest.mark.skipif(
    not hasattr(os, "pwrite"),
    reason="direct SEG-Y export requires POSIX os.pwrite",
)


def _make_3d_spec() -> SegySpec:
    spec = get_segy_standard(1).customize(
        trace_header_fields=[
            HeaderField(name="inline", byte=189, format=ScalarType.INT32),
            HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            HeaderField(name="coordinate_scalar", byte=71, format=ScalarType.INT16),
            HeaderField(name="cdp_x", byte=181, format=ScalarType.INT32),
            HeaderField(name="cdp_y", byte=185, format=ScalarType.INT32),
        ]
    )
    spec.segy_standard = SegyStandard.REV1
    spec.trace.data.format = ScalarType.FLOAT32
    return spec


def _make_minimal_mdio(mdio_dir: Path, segy_spec: SegySpec, *, shards: tuple[int, ...] | None = (4, 4, 8)) -> Path:
    """Create a lightweight Zarr v3 MDIO group for unit-testing exporter gates."""
    grp = zarr.open_group(mdio_dir, mode="w", zarr_format=3)
    grp.attrs["attributes"] = {"defaultVariableName": "amplitude"}
    grp.create_array("amplitude", shape=(4, 4, 8), chunks=(2, 2, 4), shards=shards, dtype=np.float32)
    grp.create_array("headers", shape=(4, 4), chunks=(2, 2), dtype=to_numpy_dtype(build_mdio_header_type(segy_spec)))
    grp.create_array("trace_mask", data=np.ones((4, 4), dtype=bool), chunks=(2, 2))
    file_hdr = grp.create_array("segy_file_header", shape=(), dtype=np.uint8)
    file_hdr.attrs["textHeader"] = "\n".join([" " * 80] * 40)
    file_hdr.attrs["binaryHeader"] = {
        "sample_interval": 2000,
        "samples_per_trace": 8,
        "segy_revision_major": 1,
        "segy_revision_minor": 0,
    }
    return mdio_dir


class TestExportPlanning:
    """Unit tests for N-D offset planning and RAM-bounded worker sizing."""

    def test_plan_live_mask_and_tasks_offsets(self) -> None:
        """The planner computes exact C-order shard row offsets and totals."""
        mask = np.array([[1, 0, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 1, 0]], dtype=bool)
        planner = _ExportTaskPlanner(mask, None, (2, 4))
        tasks = list(planner)
        assert sum(task.live_traces for task in tasks) == 7
        by_coord = {t.spatial_index: t for t in tasks}
        assert set(by_coord) == {(0, 0), (0, 1), (1, 0), (1, 1)}
        assert by_coord[(0, 0)].row_start.tolist() == [0, 4]
        assert by_coord[(0, 1)].row_start.tolist() == [3, 4]
        assert by_coord[(1, 0)].row_start.tolist() == [4]
        assert by_coord[(1, 1)].row_start.tolist() == [6]
        for task in tasks:
            assert np.array_equal(task.unpack_mask(), mask[task.spatial_slices])

        empty = _ExportTaskPlanner(mask, np.zeros_like(mask), (2, 4))
        assert list(empty) == []
        with pytest.raises(ValueError, match="Selection mask and trace mask shapes do not match"):
            list(_ExportTaskPlanner(mask, np.ones((2, 2), dtype=bool), (2, 4)))

    @pytest.mark.parametrize(
        ("shape", "shard_shape", "window_bytes"),
        [
            ((19,), (4,), 8),  # 1D spatial (2D PostStack)
            ((9, 11), (3, 4), 33),  # 2D spatial (3D PostStack)
            ((4, 5, 7), (2, 2, 3), 70),  # 3D spatial (4D Gather)
            ((3, 4, 3, 5), (1, 2, 2, 3), 60),  # 4D spatial (5D COCA / Shot-Receiver-Line)
            ((2, 3, 2, 2, 6), (1, 1, 1, 1, 4), 24),  # 5D spatial (6D OBN)
            ((2, 2, 5, 3, 6), (1, 1, 2, 2, 4), 72),  # 5D spatial (6D Streamer Field)
        ],
    )
    def test_nd_windowed_task_planning_matches_reference_across_ranks(
        self,
        shape: tuple[int, ...],
        shard_shape: tuple[int, ...],
        window_bytes: int,
    ) -> None:
        """Unified N-D windowed offset planning matches exact C-order trace ranks from 1D to 5D."""
        rng = np.random.default_rng(100 + len(shape) + window_bytes)
        mask = rng.random(shape) > 0.45

        rank_grid = (np.cumsum(mask.ravel(), dtype=np.int64) - 1).reshape(shape)

        for wb in (64 * 1024**2, window_bytes):
            planner = _ExportTaskPlanner(mask, None, shard_shape, window_bytes=wb)
            visited = np.zeros(shape, dtype=bool)
            for task in planner:
                sub_mask = mask[task.spatial_slices]
                assert np.any(sub_mask)
                assert task.live_traces == np.count_nonzero(sub_mask)
                assert not np.any(visited[task.spatial_slices])
                visited[task.spatial_slices] = True
                assert task.row_start.shape == sub_mask.shape[:-1]
                assert np.array_equal(task.unpack_mask(), sub_mask)

                for outer_idx in np.ndindex(sub_mask.shape[:-1]):
                    base = int(task.row_start[outer_idx])
                    for offset_in_row, last_local in enumerate(np.flatnonzero(sub_mask[outer_idx])):
                        global_coord = tuple(
                            s.start + idx
                            for s, idx in zip(task.spatial_slices, (*outer_idx, int(last_local)), strict=True)
                        )
                        assert base + offset_in_row == int(rank_grid[global_coord])
            assert np.all(visited[mask])

    @_REQUIRES_OBSTORE
    def test_plan_export_bounds_workers_under_ram_limit(self, tmp_path: Path) -> None:
        """_plan_export caps worker count under tight host RAM while keeping Blosc threads >= 1."""
        arr = zarr.create_array(
            store=tmp_path / "plan.zarr",
            shape=(512, 512, 2000),
            chunks=(64, 64, 64),
            shards=(256, 256, 256),
            dtype=np.float32,
            zarr_format=3,
        )
        codec_spec = ShardCodecSpec.from_array(arr, read_only=True)
        assert codec_spec is not None

        trace = _make_3d_spec().trace
        trace.data.samples = arr.shape[-1]
        trace.data.format = ScalarType.INT16
        header_bytes = trace.header.itemsize
        worker_bytes = _export_worker_bytes(codec_spec, trace, buffered_header_bytes=header_bytes)
        trace.header.item_size = 2 * header_bytes
        wider = _export_worker_bytes(codec_spec, trace, buffered_header_bytes=header_bytes)
        assert wider - worker_bytes == np.prod(arr.chunks[:-1]) * header_bytes

        fake_mem = SimpleNamespace(total=2 * 1024**3, available=2 * 1024**3)
        planner = _ExportTaskPlanner(np.ones((8, 8), dtype=bool), None, (1, 1))
        with patch.object(_shard_exporter, "virtual_memory", return_value=fake_mem):
            plan, tasks = _plan_export(tasks=planner, export_cpus=32, worker_bytes=worker_bytes)
        assert 1 <= plan.num_workers < 32
        assert plan.blosc_threads is not None
        assert plan.blosc_threads >= 1
        assert plan.total is None
        assert [task.spatial_index for task in tasks] == list(np.ndindex(8, 8))

    @_REQUIRES_OBSTORE
    def test_sharded_worker_budgets_batched_serialization_scratch(self, tmp_path: Path) -> None:
        """A long 2D sharded row bounds serialization scratch instead of scaling with row length."""
        arr = zarr.create_array(
            store=tmp_path / "wide.zarr",
            shape=(8192, 16384),
            chunks=(8192, 128),
            shards=(8192, 16384),
            dtype=np.float32,
            zarr_format=3,
        )
        codec_spec = ShardCodecSpec.from_array(arr, read_only=True)
        assert codec_spec is not None
        trace = _make_3d_spec().trace
        trace.data.samples = arr.shape[-1]
        worker_bytes = _export_worker_bytes(codec_spec, trace, buffered_header_bytes=0)

        # Halving the batch reduces the three serialization buffers, without
        # changing the sample or read buffers. Both batches exceed decode scratch.
        mib = 1024**2
        with patch.object(_shard_exporter, "_SERIALIZATION_BATCH_BYTES", 4 * mib):
            smaller = _export_worker_bytes(codec_spec, trace, buffered_header_bytes=0)
        assert abs((worker_bytes - smaller) - 12 * mib) < 3 * trace.itemsize
        assert _shard_exporter._traces_per_batch(16 * mib) == 1

    @_REQUIRES_OBSTORE
    def test_unsharded_worker_budgets_prefetch_and_batched_serialization(self, tmp_path: Path) -> None:
        """A large 2D row needs a full sample buffer but only bounded serialization scratch space."""
        arr = zarr.create_array(
            store=tmp_path / "wide.zarr", shape=(8192, 16384), chunks=(8192, 128), dtype=np.float32, zarr_format=3
        )
        spec = ChunkCodecSpec.for_export(arr)
        assert spec is not None
        trace = _make_3d_spec().trace
        trace.data.samples = arr.shape[-1]
        worker_bytes = _export_worker_bytes(spec, trace, buffered_header_bytes=0)
        mib = 1024**2
        # 512 MiB of samples plus eight 4 MiB reads and at least two nearly 8 MiB serialization buffers.
        overhead = worker_bytes - WORKER_BASE_BYTES - arr.nbytes
        assert 32 * mib + 2 * (8 * mib - trace.itemsize) <= overhead < 64 * mib
        assert chunk_read_buffer_bytes(8 * mib, 32) == 64 * mib
        assert chunk_read_buffer_bytes(128 * mib, 32) == 128 * mib

    @_REQUIRES_OBSTORE
    def test_export_worker_bytes_budgets_fine_chunk_shard_indices(self, tmp_path: Path) -> None:
        """Fine-chunked shards with large indices are budgeted in per-worker RAM estimation."""
        arr = zarr.create_array(
            store=tmp_path / "fine_idx.zarr",
            shape=(128, 128, 4096),
            chunks=(1, 1, 1),
            shards=(128, 128, 128),
            dtype=np.float32,
            zarr_format=3,
        )
        codec_spec = ShardCodecSpec.from_array(arr, read_only=True)
        assert codec_spec is not None
        trace = _make_3d_spec().trace
        trace.data.samples = arr.shape[-1]
        worker_bytes = _export_worker_bytes(codec_spec, trace, buffered_header_bytes=trace.header.itemsize)
        # 32 time shards x 32 MiB decoded indices = 1 GiB plus bounded in-flight index fetches.
        assert worker_bytes >= 1024**3 + 256 * 1024**2


class TestShardedExportValidationAndGates:
    """Validation, fallback gates, error parity, and atomic cleanup unit contracts."""

    def test_output_path_validation_aligned_across_backends(self, tmp_path: Path) -> None:
        """Directory targets and missing parents fail fast identically for fsspec and obstore."""
        spec = _make_3d_spec()
        unused_mdio = tmp_path / "unused.mdio"
        existing_dir = tmp_path / "existing_dir"
        existing_dir.mkdir()
        missing_parent_out = tmp_path / "no_such_dir" / "out.sgy"

        clients: tuple[Literal["obstore"] | None, ...] = (None, "obstore")
        for client in clients:
            with pytest.raises(IsADirectoryError):
                mdio_to_segy(spec, unused_mdio, existing_dir, client=client)
            with pytest.raises(FileNotFoundError):
                mdio_to_segy(spec, unused_mdio, missing_parent_out, client=client)

        with patch.object(_shard_exporter, "zarr_open_group") as mock_open, pytest.raises(IsADirectoryError):
            mdio_to_segy(spec, unused_mdio, existing_dir, client="obstore")
        mock_open.assert_not_called()

    def test_invalid_client_identifier_raises_value_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unsupported client values raise ValueError consistently with or without distributed."""
        spec = _make_3d_spec()
        with pytest.raises(ValueError, match="Unsupported client"):
            segy_to_mdio(
                spec,
                TemplateRegistry().get("PostStack3DTime"),
                tmp_path / "unused.sgy",
                tmp_path / "bad.mdio",
                overwrite=True,
                client="unknown",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="Unsupported client"):
            mdio_to_segy(spec, tmp_path / "unused.mdio", tmp_path / "bad.sgy", client="unknown")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported client"):
            mdio_to_segy(spec, tmp_path / "unused.mdio", tmp_path / "bad.sgy", client=123)  # type: ignore[arg-type]
        monkeypatch.setattr(mdio_converter, "distributed", None)
        with pytest.raises(ValueError, match="Unsupported client"):
            mdio_to_segy(spec, tmp_path / "unused.mdio", tmp_path / "bad.sgy", client=123)  # type: ignore[arg-type]

    @pytest.mark.skipif(os.name != "posix", reason="POSIX file mode bits")
    @pytest.mark.parametrize("mode", [0o600, 0o444, 0o1640])
    def test_staged_local_segy_path_preserves_existing_permissions(self, tmp_path: Path, mode: int) -> None:
        """Keep staging private and writable; restore only ordinary permissions on success."""
        existing = tmp_path / "existing.sgy"
        existing.write_bytes(b"old")
        existing.chmod(mode)

        with staged_local_segy_path(existing) as tmp_out:
            assert stat.S_IMODE(tmp_out.stat().st_mode) == 0o600
            tmp_out.write_bytes(b"new")
        assert existing.read_bytes() == b"new"
        assert stat.S_IMODE(existing.stat().st_mode) == mode & 0o777

    def test_new_output_uses_default_permissions(self, tmp_path: Path) -> None:
        """New files get the same permissions as a regular file in the same directory."""
        reference = tmp_path / "reference"
        reference.touch()
        fresh = tmp_path / "fresh.sgy"
        with staged_local_segy_path(fresh) as tmp_fresh:
            tmp_fresh.write_bytes(b"created")
        assert fresh.read_bytes() == b"created"
        assert stat.S_IMODE(fresh.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)

    def test_no_pwrite_gate_returns_none_and_warns(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Direct export returns None and logs a warning whenever os.pwrite is unavailable."""
        spec = _make_3d_spec()
        monkeypatch.delattr(os, "pwrite", raising=False)
        assert try_stream_to_segy(spec, UPath(tmp_path / "unused.mdio"), tmp_path / "no_pwrite.sgy") is None
        assert "os.pwrite" in caplog.text

    @pytest.mark.parametrize("client", [None, "obstore"])
    def test_remote_output_rejected_before_io(self, client: Literal["obstore"] | None) -> None:
        """Reject remote destinations without opening the source or staging any output."""
        output = UPath("memory://bucket/out.sgy")
        with (
            patch.object(mdio_converter, "open_mdio") as mock_open,
            patch.object(mdio_converter, "staged_local_segy_path") as mock_stage,
            patch.object(mdio_converter, "try_stream_to_segy") as mock_fast,
            pytest.raises(ValueError, match="SEG-Y output must be a local path.*memory"),
        ):
            mdio_to_segy(_make_3d_spec(), "unused.mdio", output, client=client)
        mock_open.assert_not_called()
        mock_stage.assert_not_called()
        mock_fast.assert_not_called()
        assert not output.exists()

    def test_cloud_output_requires_obstore_client(self) -> None:
        """Reject unsupported cloud requests before resolving either store."""
        with (
            patch.object(mdio_converter, "resolve_mdio_store", side_effect=AssertionError),
            pytest.raises(ValueError, match="client='obstore'"),
        ):
            mdio_to_segy(_make_3d_spec(), "unused.mdio", "s3://bucket/out.sgy", client=None)
        with (
            patch.object(mdio_converter, "resolve_mdio_store", side_effect=AssertionError),
            pytest.raises(ValueError, match="Unsupported client"),
        ):
            mdio_to_segy(_make_3d_spec(), "unused.mdio", "s3://bucket/out.sgy", client="foo")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_output",
        [
            "s3://bucket",
            "s3://bucket/",
            "s3://bucket/exports/",
            "s3://bucket/a//b.sgy",
            "s3://bucket/exports/.",
            "s3://bucket/a/../b.sgy",
        ],
    )
    def test_cloud_output_rejects_ambiguous_keys(self, bad_output: str) -> None:
        """Malformed, directory-like, and dot-segment keys fail with a specific message before I/O."""
        with (
            patch.object(mdio_converter, "resolve_mdio_store", side_effect=AssertionError),
            pytest.raises(ValueError, match="Invalid cloud SEG-Y object key"),
        ):
            mdio_to_segy(_make_3d_spec(), "unused.mdio", bad_output, client="obstore")

    @_REQUIRES_OBSTORE
    def test_cloud_output_rejects_generic_http_store(self, tmp_path: Path) -> None:
        """Generic HTTPS URLs fail upfront via obstore.parse_scheme before scanning masks or encoding."""
        spec = _make_3d_spec()
        source = _make_minimal_mdio(tmp_path / "test.mdio", spec)
        with (
            patch.object(_ExportTaskPlanner, "count_live_traces", side_effect=AssertionError),
            patch.object(_shard_exporter, "_encode_column", side_effect=AssertionError),
            pytest.raises(ValueError, match="generic HTTP store"),
        ):
            mdio_to_segy(spec, source, "https://example.com/exports/out.sgy", client="obstore")

    @_REQUIRES_OBSTORE
    def test_cloud_validation_precedes_upload(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Neither empty selections nor unsupported CF encoding can start an upload."""
        spec = _make_3d_spec()
        source = _make_minimal_mdio(tmp_path / "test.mdio", spec)
        output = "gs://bucket/out.sgy"
        with (
            patch.object(_cloud_export, "_open_writer", side_effect=AssertionError),
            patch.object(mdio_converter, "_export_with_dask", side_effect=AssertionError),
        ):
            with pytest.raises(ValueError, match="Live mask is empty"):
                mdio_to_segy(spec, source, output, selection_mask=np.zeros((4, 4), dtype=bool), client="obstore")
            # Huge-grid precount path also exits immediately on empty mask without scanning twice.
            monkeypatch.setattr(_cloud_export, "_MIN_PART_BYTES", 1)
            monkeypatch.setitem(
                _cloud_export._STORE_LIMITS,
                "gcs",
                _cloud_export._StoreLimits(max_parts=1, max_part_bytes=5 * 1024**3, max_object_bytes=5 * 1024**4),
            )
            with (
                patch.object(_ExportTaskPlanner, "output_windows", side_effect=AssertionError),
                pytest.raises(ValueError, match="Live mask is empty"),
            ):
                mdio_to_segy(spec, source, output, selection_mask=np.zeros((4, 4), dtype=bool), client="obstore")
            zarr.open_group(source, mode="r+")["amplitude"].attrs["scale_factor"] = 2
            with pytest.raises(ValueError, match="eligible for direct obstore export"):
                mdio_to_segy(spec, source, output, client="obstore")

    @_REQUIRES_OBSTORE
    def test_cloud_output_never_replaces_an_existing_object(self, tmp_path: Path) -> None:
        """Do not even open the writer when the requested key exists."""
        spec = _make_3d_spec()
        source = _make_minimal_mdio(tmp_path / "test.mdio", spec)
        obs = get_obstore()
        store = obs.store.MemoryStore()
        obs.put(store, "source.sgy", b"original")
        with (
            patch.object(obs.store, "from_url", return_value=store),
            patch.object(obs, "open_writer_async", side_effect=AssertionError),
            pytest.raises(FileExistsError, match="source.sgy"),
        ):
            mdio_to_segy(spec, source, "s3://bucket/source.sgy", client="obstore")
        assert bytes(obs.get(store, "source.sgy").bytes()) == b"original"

    @_REQUIRES_OBSTORE
    def test_cloud_failure_does_not_publish_partial_output(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Failure after a successful window must not commit a partial object or fall back, and warns on split slabs."""
        spec = _make_3d_spec()
        source = _make_minimal_mdio(tmp_path / "test.mdio", spec)
        obs = get_obstore()
        store = obs.store.MemoryStore()
        trace_bytes = 240 + 8 * 4
        tiny_plan = _cloud_export._CloudPlan(
            part_size=1024,
            upload_concurrency=2,
            workers=1,
            window_budget_bytes=4 * trace_bytes,
            max_window_traces=4,
            target_window_traces=2,
        )
        with (
            caplog.at_level(logging.WARNING),
            patch.object(obs.store, "from_url", return_value=store),
            patch.object(_cloud_export, "_plan_cloud_resources", return_value=tiny_plan),
            patch.object(_shard_exporter, "_encode_column", side_effect=[4, OSError("failed read")]),
            patch.object(mdio_converter, "_export_with_dask", side_effect=AssertionError),
            pytest.raises(OSError, match="failed read"),
        ):
            mdio_to_segy(spec, source, "az://bucket/out.sgy", client="obstore")
        assert "smaller than one 8-trace chunk slab" in caplog.text
        with pytest.raises((FileNotFoundError, obs.exceptions.NotFoundError)):
            obs.head(store, "out.sgy")

    @_REQUIRES_OBSTORE
    def test_cloud_upload_error_aborts_before_next_window_encode(self, tmp_path: Path) -> None:
        """An async writer failure wakes wait_for and stops before encoding another window or closing."""
        spec = _make_3d_spec()
        source = _make_minimal_mdio(tmp_path / "test.mdio", spec)
        trace_bytes = 240 + 8 * 4
        tiny_plan = _cloud_export._CloudPlan(
            part_size=2 * trace_bytes,
            upload_concurrency=1,
            workers=1,
            window_budget_bytes=4 * trace_bytes,
            max_window_traces=4,
            target_window_traces=4,
        )
        close_mock = AsyncMock()
        writes = 0

        async def failing_write(data: bytes | bytearray) -> int:
            nonlocal writes
            writes += 1
            if writes == 1:
                return len(data)
            await asyncio.sleep(0.02)
            msg = "upload dropped"
            raise OSError(msg)

        fake_writer = SimpleNamespace(write=failing_write, close=close_mock)
        with (
            patch.object(_cloud_export, "_plan_cloud_resources", return_value=tiny_plan),
            patch.object(_cloud_export, "_open_writer", return_value=fake_writer),
            patch.object(_cloud_export, "_encode_window", wraps=_cloud_export._encode_window) as encode_win,
            pytest.raises(OSError, match="upload dropped"),
        ):
            mdio_to_segy(spec, source, "s3://bucket/out.sgy", client="obstore")
        # Window 1 encoded and failed on upload; window 2 must not be encoded and close must never run.
        assert encode_win.call_count == 1
        close_mock.assert_not_called()

    @_REQUIRES_OBSTORE
    def test_cloud_encode_error_cancels_in_flight_upload(self, tmp_path: Path) -> None:
        """An encode failure on a later window cancels the still-uploading previous window."""
        spec = _make_3d_spec()
        source = _make_minimal_mdio(tmp_path / "test.mdio", spec)
        trace_bytes = 240 + 8 * 4
        tiny_plan = _cloud_export._CloudPlan(
            part_size=trace_bytes,
            upload_concurrency=2,
            workers=1,
            window_budget_bytes=16 * trace_bytes,
            max_window_traces=4,
            target_window_traces=4,
        )
        cancelled = False
        close_mock = AsyncMock()
        writes = 0

        async def slow_write(data: bytes | bytearray) -> int:
            nonlocal writes, cancelled
            writes += 1
            if writes <= 2:
                return len(data)
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return len(data)

        fake_writer = SimpleNamespace(write=slow_write, close=close_mock)
        with (
            patch.object(_cloud_export, "_plan_cloud_resources", return_value=tiny_plan),
            patch.object(_cloud_export, "_open_writer", return_value=fake_writer),
            patch.object(_shard_exporter, "_encode_column", side_effect=[4, OSError("bad chunk")]),
            pytest.raises(OSError, match="bad chunk"),
        ):
            mdio_to_segy(spec, source, "s3://bucket/out.sgy", client="obstore")
        assert cancelled
        close_mock.assert_not_called()

    def test_shard_index_cache_reuses_evicts_and_clears_failures(self) -> None:
        """ShardIndexCache deduplicates hits, evicts by bytes/index count, drops Tasks, and never caches errors."""
        layout = SimpleNamespace(spec=SimpleNamespace(raw_index_bytes=10))
        cache = ShardIndexCache(max_bytes=20, max_indices=4)
        fetch = AsyncMock(
            side_effect=[["a"], ["b"], ["c"], ["a2"], OSError("transient"), ["d"], ["e1", "e2"], ["e3", "e4"], ["e5"]]
        )

        async def exercise() -> None:
            with patch.object(_shard_reader, "_column_indices", fetch):
                assert await cache.get_column_indices(layout, ["p1"]) == ["a"]  # type: ignore[arg-type]
                assert await cache.get_column_indices(layout, ["p1"]) == ["a"]  # type: ignore[arg-type]
                assert fetch.call_count == 1
                # Completed entry is stored as a plain list, not an asyncio.Task.
                assert isinstance(cache._entries[("p1",)][2], list)
                assert await cache.get_column_indices(layout, ["p2"]) == ["b"]  # type: ignore[arg-type]
                # Touch p1 so p2 is LRU, then insert p3 to evict p2.
                assert await cache.get_column_indices(layout, ["p1"]) == ["a"]  # type: ignore[arg-type]
                assert await cache.get_column_indices(layout, ["p3"]) == ["c"]  # type: ignore[arg-type]
                assert ("p2",) not in cache._entries
                # Oversized entry (3 * 10 > 20) bypasses cache.
                assert await cache.get_column_indices(layout, ["x", "y", "z"]) == ["a2"]  # type: ignore[arg-type]
                # Failed fetch must not poison the cache.
                with pytest.raises(OSError, match="transient"):
                    await cache.get_column_indices(layout, ["p4"])  # type: ignore[arg-type]
                assert ("p4",) not in cache._entries
                assert await cache.get_column_indices(layout, ["p4"]) == ["d"]  # type: ignore[arg-type]
                # Index-count cap bounds individual index objects across multi-shard columns.
                capped = ShardIndexCache(max_bytes=10_000, max_indices=3)
                assert await capped.get_column_indices(layout, ["e1", "e2"]) == ["e1", "e2"]  # type: ignore[arg-type]
                assert await capped.get_column_indices(layout, ["e3", "e4"]) == ["e3", "e4"]  # type: ignore[arg-type]
                # Second 2-shard column evicts the first to stay <= 3 indices total.
                assert ("e1", "e2") not in capped._entries
                assert await capped.get_column_indices(layout, ["e5"]) == ["e5"]  # type: ignore[arg-type]
                assert capped._current_indices == 3

        asyncio.run(exercise())

    @_REQUIRES_OBSTORE
    @_REQUIRES_PWRITE
    def test_zarr_internals_and_cf_coding_fallback_gates(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Missing Zarr internals and CF mask/scale attributes cause direct export to fall back."""
        spec = _make_3d_spec()
        mdio_dir = _make_minimal_mdio(tmp_path / "gates.mdio", spec)

        with (
            patch.object(_shard_layout, "_ZARR_INTERNALS_AVAILABLE", False),
            caplog.at_level(logging.WARNING, logger="mdio.segy"),
        ):
            assert try_stream_to_segy(spec, UPath(mdio_dir), tmp_path / "no_zarr_internals.sgy") is None
        assert "internals unavailable" in caplog.text

        grp = zarr.open_group(mdio_dir, mode="r+")
        for attr_key, attr_val in (("scale_factor", 2.0), ("add_offset", 1.0), ("_FillValue", -999.0)):
            grp["amplitude"].attrs[attr_key] = attr_val
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_exporter"):
                assert try_stream_to_segy(spec, UPath(mdio_dir), tmp_path / f"cf_{attr_key}.sgy") is None
            assert "CF mask/scale coding" in caplog.text
            del grp["amplitude"].attrs[attr_key]

    @_REQUIRES_OBSTORE
    def test_unsharded_layout_eligibility(self, tmp_path: Path) -> None:
        """Reject strict reads, v2 and wrapped shards even when Zarr reports no shard shape."""
        store = tmp_path / "layout.zarr"
        create = partial(zarr.create_array, shape=(4, 8), chunks=(4, 4), dtype=np.float32)
        v2 = create(store=store / "v2", zarr_format=2)
        assert ChunkCodecSpec.for_export(v2) is None
        strict = create(store=store / "strict", zarr_format=3, config={"read_missing_chunks": False})
        assert ChunkCodecSpec.for_export(strict) is None
        with pytest.warns(UserWarning, match="sharding_indexed"):
            wrapped = create(
                store=store / "wrapped",
                serializer=ShardingCodec(chunk_shape=(2, 2)),
                compressors=[GzipCodec()],
                zarr_format=3,
            )
        assert wrapped.shards is None
        assert ChunkCodecSpec.for_export(wrapped) is None

        plain = create(store=store / "plain", zarr_format=3)
        planned = ChunkCodecSpec.for_export(plain)
        assert planned is not None
        sharded = create(store=store / "sharded", zarr_format=3, shards=(4, 8))
        with pytest.raises(RuntimeError, match="layout changed"):
            ChunkLayout.open_for_export(sharded, planned.geometry)

    @_REQUIRES_OBSTORE
    @_REQUIRES_PWRITE
    def test_error_conditions_match_dask_path(self, tmp_path: Path) -> None:
        """Empty mask, shape mismatch, and missing segy_file_header raise expected errors."""
        spec = _make_3d_spec()
        mdio_dir = _make_minimal_mdio(tmp_path / "err.mdio", spec)

        with pytest.raises(ValueError, match="Selection mask and trace mask shapes do not match"):
            try_stream_to_segy(spec, UPath(mdio_dir), tmp_path / "m.sgy", np.ones((2, 2), dtype=bool))
        with pytest.raises(ValueError, match="Live mask is empty"):
            try_stream_to_segy(spec, UPath(mdio_dir), tmp_path / "e.sgy", np.zeros((4, 4), dtype=bool))

        zarr.open_group(mdio_dir, mode="r+").get_array("trace_mask").resize((4, 3))
        with pytest.raises(ValueError, match="Shape mismatch"):
            try_stream_to_segy(spec, UPath(mdio_dir), tmp_path / "inconsistent.sgy")

        del zarr.open_group(mdio_dir, mode="r+")["segy_file_header"]
        with pytest.raises(MDIOMissingVariableError):
            try_stream_to_segy(spec, UPath(mdio_dir), tmp_path / "nohdr.sgy")

    @_REQUIRES_OBSTORE
    @_REQUIRES_PWRITE
    def test_unsharded_read_failure_preserves_destination(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed object GET must not be treated as an absent fill chunk or trigger Dask."""
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "1")
        spec = _make_3d_spec()
        mdio_dir = _make_minimal_mdio(tmp_path / "chunked.mdio", spec, shards=None)
        output = tmp_path / "existing.sgy"
        output.write_bytes(b"original")
        with (
            patch("obstore.get_async", side_effect=PermissionError("chunk access denied")),
            patch.object(mdio_converter, "_export_with_dask") as fallback,
            pytest.raises(PermissionError, match="chunk access denied"),
        ):
            mdio_to_segy(spec, mdio_dir, output, client="obstore")
        fallback.assert_not_called()
        assert output.read_bytes() == b"original"
        assert not list(tmp_path.glob(".existing.sgy.*.tmp"))

    @_REQUIRES_OBSTORE
    @_REQUIRES_PWRITE
    def test_atomic_cleanup_on_worker_failure(self, tmp_path: Path) -> None:
        """Mid-export worker errors leave neither output_path nor stray .tmp staging files."""
        spec = _make_3d_spec()
        mdio_dir = _make_minimal_mdio(tmp_path / "fail.mdio", spec)
        failed_out = tmp_path / "failed_out.sgy"

        with (
            patch.object(_shard_exporter, "_run_export_tasks", side_effect=OSError("simulated I/O error")),
            pytest.raises(OSError, match="simulated I/O error"),
        ):
            mdio_to_segy(spec, mdio_dir, failed_out, client="obstore")

        assert not failed_out.exists()
        assert list(tmp_path.glob(".failed_out.sgy.*.tmp")) == []

    @_REQUIRES_OBSTORE
    @_REQUIRES_PWRITE
    def test_worker_trace_count_checked_against_plan(self, tmp_path: Path) -> None:
        """Worker reports cannot determine their own expected output size."""
        spec = _make_3d_spec()
        mdio_dir = _make_minimal_mdio(tmp_path / "short.mdio", spec)
        with (
            patch.object(_shard_exporter, "_export_column", return_value=15),
            pytest.raises(RuntimeError, match="wrote 15 traces, expected 16"),
        ):
            mdio_to_segy(spec, mdio_dir, tmp_path / "short.sgy", client="obstore")

    @_REQUIRES_OBSTORE
    @_REQUIRES_PWRITE
    def test_incomplete_writes_preserve_output(self, tmp_path: Path) -> None:
        """Reject short output even when the source reports all traces live."""
        spec = _make_3d_spec()
        mdio_dir = _make_minimal_mdio(tmp_path / "bad_blocks.mdio", spec)
        output = tmp_path / "existing.sgy"
        output.write_bytes(b"original")
        with (
            patch.object(_shard_exporter, "_pwrite_all"),
            pytest.raises(RuntimeError, match="byte count"),
        ):
            mdio_to_segy(spec, mdio_dir, output, client="obstore")
        assert output.read_bytes() == b"original"
        assert not list(tmp_path.glob(".existing.sgy.*.tmp"))
