"""Unit tests for ``obstore``-backed streaming Zarr v3 ``ShardLayout``/``ShardColumn`` and planning."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
import zarr
from numpy.testing import assert_array_equal
from segy.config import SegyFileSettings
from segy.standards import get_segy_standard
from upath import UPath
from zarr.codecs import BloscCodec
from zarr.codecs import BytesCodec
from zarr.codecs import ShardingCodec
from zarr.core.chunk_utils import ChunkTransform
from zarr.errors import ChunkNotFoundError
from zarr.storage import FsspecStore
from zarr.storage import LocalStore
from zarr.storage import MemoryStore as ZarrMemoryStore
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.api.io import to_mdio
from mdio.builder.templates.seismic_3d_poststack import Seismic3DPostStackTemplate
from mdio.builder.xarray_builder import to_xarray_dataset
from mdio.core.dimension import Dimension
from mdio.core.grid import Grid
from mdio.ingestion.dataset_factory import build_mdio_dataset
from mdio.ingestion.schema.resolver import SchemaResolver
from mdio.ingestion.segy.serializer import extract_non_dim_coords
from mdio.ingestion.segy.serializer import stage_mdio
from mdio.segy import _obstore
from mdio.segy import _shard_layout
from mdio.segy import _shard_writer
from mdio.segy import _workers
from mdio.segy import blocked_io
from mdio.segy._pool import MAX_BLOSC_THREADS_PER_WORKER
from mdio.segy._pool import WORKER_MEMORY_TOTAL_FRACTION
from mdio.segy._pool import blosc_threads_per_worker
from mdio.segy._pool import memory_bounded_worker_count
from mdio.segy._shard_layout import IneligibleShardLayoutError
from mdio.segy._shard_layout import ShardCodecSpec
from mdio.segy._shard_layout import ShardGeometry
from mdio.segy._shard_layout import ShardLayout
from mdio.segy._shard_writer import ShardColumn
from mdio.segy._workers import TraceWorkerConfig
from mdio.segy._workers import build_trace_worker_state
from mdio.segy.file import SegyFileInfo

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from obstore import AsyncWritableFile
    from obstore.store import ObjectStore
    from zarr.abc.store import Store

obstore = pytest.importorskip("obstore")
ObstoreMemoryStore = obstore.store.MemoryStore


def _make_store(store_kind: str, tmp_path: Path) -> Store:
    if store_kind == "local":
        return LocalStore(tmp_path / "local.zarr")
    if store_kind == "obstore_memory":
        return ZarrObjectStore(ObstoreMemoryStore())
    if store_kind == "obstore_local":
        return ZarrObjectStore(obstore.store.LocalStore(prefix=tmp_path / "native.zarr", mkdir=True))
    msg = f"Unknown store_kind: {store_kind}"
    raise ValueError(msg)


def _open_layout(arr: zarr.Array) -> ShardLayout:
    spec = ShardCodecSpec.from_array(arr)
    assert spec is not None
    return ShardLayout.open(arr, spec.geometry)


class _FailingAsyncWriter:
    """Test double for ``obstore.AsyncWritableFile`` that fails on a target key suffix."""

    def __init__(
        self,
        inner: AsyncWritableFile,
        path: str,
        *,
        fail_suffix: str,
        fail_on: Literal["write", "close", "after_close"] = "write",
    ) -> None:
        self._inner = inner
        self._path = path
        self._fail_on = fail_on if path.endswith(fail_suffix) else None
        self.closed = False

    async def write(self, data: bytes | bytearray) -> int:
        if self._fail_on == "write":
            msg = f"simulated write failure on {self._path}"
            raise RuntimeError(msg)
        return int(await self._inner.write(data))

    async def close(self) -> None:
        if self._fail_on == "close":
            msg = f"simulated close failure on {self._path}"
            raise RuntimeError(msg)
        if self._fail_on is None:
            # Let the failed close finish first to exercise rollback of a still-pending sibling.
            await asyncio.sleep(0.005)
        await self._inner.close()
        self.closed = True
        if self._fail_on == "after_close":
            msg = f"simulated after_close failure on {self._path}"
            raise RuntimeError(msg)


class TestShardColumnStoreAgnostic:
    """Store-agnostic streaming shard assembly across LocalStore and ObjectStore."""

    @pytest.mark.parametrize("store_kind", ["local", "obstore_memory", "obstore_local"])
    @pytest.mark.parametrize("compressors", [None, BloscCodec(cname="zstd", clevel=3)])
    def test_roundtrip_full_edge_and_empty_shards(
        self,
        tmp_path: Path,
        store_kind: str,
        compressors: BloscCodec | None,
    ) -> None:
        """Streamed shards decode identically via Zarr across all store types and codecs."""
        shape = (10, 9, 14)
        chunks = (4, 4, 6)
        shards = (8, 8, 12)
        store = _make_store(store_kind, tmp_path)
        arr = zarr.create_array(
            store=store,
            shape=shape,
            chunks=chunks,
            shards=shards,
            dtype=np.float32,
            fill_value=0.0,
            compressors=compressors,
            zarr_format=3,
        )
        layout = _open_layout(arr)

        rng = np.random.default_rng(42)
        expected = np.zeros(shape, dtype=np.float32)
        expected[:8, :8, :12] = rng.standard_normal((8, 8, 12)).astype(np.float32)
        # Edge spatial shard (1, 0) has live data in depth shard 1; spatial shard (1, 1) is empty.
        expected[8:10, :4, 12:14] = rng.standard_normal((2, 4, 2)).astype(np.float32)

        for si in range(2):
            for sj in range(2):
                spatial_slices = (
                    slice(si * 8, min((si + 1) * 8, shape[0])),
                    slice(sj * 8, min((sj + 1) * 8, shape[1])),
                )
                with ShardColumn(layout, spatial_slices, shape[2]) as column:
                    region = expected[spatial_slices]
                    blocks = [
                        (
                            slice(ci, min(ci + chunks[0], region.shape[0])),
                            slice(cj, min(cj + chunks[1], region.shape[1])),
                        )
                        for ci in range(0, region.shape[0], chunks[0])
                        for cj in range(0, region.shape[1], chunks[1])
                    ]
                    live_blocks = [b for b in blocks if np.any(region[b] != 0.0)]
                    for block in live_blocks:
                        sub = region[block]
                        live_mask = np.any(sub != 0.0, axis=-1)
                        live = np.nonzero(live_mask)
                        column.write(block, live, sub[live_mask])
                    column.flush()

        assert_array_equal(arr[:], expected)
        if store_kind == "local":
            assert not (tmp_path / "local.zarr" / "c" / "1" / "1" / "1").exists()

    def test_evolved_index_codec_roundtrip(self) -> None:
        """Codecs requiring ``evolve_codecs`` (e.g. default ``BloscCodec`` typesize) decode cleanly."""
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8, 8),
            chunks=(8, 8, 8),
            dtype=np.float32,
            fill_value=0.0,
            compressors=None,
            serializer=ShardingCodec(
                chunk_shape=(4, 4, 4),
                codecs=(BytesCodec(endian="little"), BloscCodec(cname="zstd", clevel=1)),
                index_codecs=(BytesCodec(endian="little"),),
                index_location="end",
            ),
            zarr_format=3,
        )
        layout = _open_layout(arr)
        with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 8) as column:
            samples = np.arange(16 * 8, dtype=np.float32).reshape((16, 8))
            live = np.nonzero(np.ones((4, 4), dtype=bool))
            column.write((slice(0, 4), slice(0, 4)), live, samples)
            column.flush()
        assert_array_equal(arr[:4, :4, :], samples.reshape((4, 4, 8)))

    def test_missing_obstore_raises_only_for_sharded_arrays(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Missing ``obstore`` fails fast on sharded arrays while leaving unsharded arrays unaffected."""
        unsharded = zarr.create_array(
            store=LocalStore(tmp_path / "unsharded.zarr"),
            shape=(8, 8),
            chunks=(4, 4),
            dtype=np.float32,
            zarr_format=3,
        )
        sharded = zarr.create_array(
            store=LocalStore(tmp_path / "sharded.zarr"),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        monkeypatch.setattr(_obstore, "_OBSTORE_AVAILABLE", False)
        assert ShardCodecSpec.from_array(unsharded) is None
        with pytest.raises(ImportError, match=r"multidimio\[sharding\]"):
            ShardCodecSpec.from_array(sharded)

    def test_fsspec_store_is_not_reinterpreted_as_obstore(self, tmp_path: Path) -> None:
        """An existing fsspec store stays on standard Zarr I/O."""
        arr = zarr.create_array(
            store=FsspecStore.from_url(str(tmp_path), storage_options={"auto_mkdir": True}),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        assert ShardCodecSpec.from_array(arr) is None

    def test_non_fixed_index_size_is_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Index codecs without a positive fixed encoded size cleanly fall back."""
        arr = zarr.create_array(
            store=LocalStore(tmp_path / "var_idx.zarr"),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        monkeypatch.setattr(ChunkTransform, "compute_encoded_size", lambda *_a, **_kw: 0)
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_layout"):
            assert ShardCodecSpec.from_array(arr) is None
        assert "non-fixed or invalid shard index size" in caplog.text

    def test_from_array_rejects_unsharded_start_indexed_fortran_and_missing_internals(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unsharded, start-indexed, F-order arrays, and missing Zarr internals fall back safely."""
        unsharded = zarr.create_array(
            store=LocalStore(tmp_path / "unsharded.zarr"),
            shape=(8, 8),
            chunks=(4, 4),
            dtype=np.float32,
            zarr_format=3,
        )
        assert ShardCodecSpec.from_array(unsharded) is None

        start_indexed = zarr.create_array(
            store=LocalStore(tmp_path / "start_idx.zarr"),
            shape=(8, 8),
            chunks=(8, 8),
            dtype=np.float32,
            serializer=ShardingCodec(chunk_shape=(4, 4), index_location="start"),
            zarr_format=3,
        )
        assert ShardCodecSpec.from_array(start_indexed) is None

        fortran_order = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            config={"order": "F"},
            zarr_format=3,
        )
        assert ShardCodecSpec.from_array(fortran_order) is None

        valid_sharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        assert ShardCodecSpec.from_array(valid_sharded) is not None

        monkeypatch.setattr(_shard_layout, "_ZARR_INTERNALS_AVAILABLE", False)
        assert ShardCodecSpec.from_array(valid_sharded) is None

    def test_from_array_falls_back_on_partial_zarr_api_drift(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """API/signature drift in private Zarr helpers returns None instead of crashing."""
        valid_sharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            zarr_format=3,
        )

        def _broken_evolve(*_args: object, **_kwargs: object) -> object:
            msg = "simulated zarr internal API signature change"
            raise AttributeError(msg)

        monkeypatch.setattr(_shard_layout, "evolve_codecs", _broken_evolve)
        assert ShardCodecSpec.from_array(valid_sharded) is None

    def test_read_missing_chunks_declines_read_only_but_allows_writes(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Strict ``read_missing_chunks=False`` declines read-only layouts while keeping writes eligible."""
        store = ZarrObjectStore(ObstoreMemoryStore())
        strict_arr = zarr.create_array(
            store=store,
            shape=(16, 8, 8),
            chunks=(4, 4, 4),
            shards=(8, 8, 8),
            dtype=np.float32,
            fill_value=0.0,
            config={"read_missing_chunks": False},
            zarr_format=3,
        )
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_layout"):
            assert ShardCodecSpec.from_array(strict_arr, read_only=True) is None
        assert len(caplog.messages) == 1
        assert "read_missing_chunks" in caplog.messages[0]
        assert "falling back to standard Zarr reads" in caplog.messages[0]
        assert ShardCodecSpec.from_array(strict_arr) is not None
        with pytest.raises(ChunkNotFoundError):
            _ = strict_arr[:]
        planned = ShardCodecSpec.from_array(zarr.open_array(store, mode="r"), read_only=True)
        assert planned is not None
        assert planned.metadata == strict_arr.metadata
        caplog.clear()
        with patch.object(_shard_layout, "get_obstore") as get_obstore:
            with pytest.raises(IneligibleShardLayoutError, match="read_missing_chunks"):
                ShardLayout.open(strict_arr, planned.geometry, read_only=True)
            get_obstore.assert_not_called()
        assert not caplog.messages

    def test_write_after_flush_or_abort_raises(self) -> None:
        """Writing to a ``ShardColumn`` after ``flush()`` or ``abort()`` raises."""
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8, 8),
            chunks=(4, 4, 4),
            shards=(8, 8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        layout = _open_layout(arr)
        live = np.nonzero(np.ones((4, 4), dtype=bool))
        samples = np.ones((16, 8), dtype=np.float32)

        column = ShardColumn(layout, (slice(0, 8), slice(0, 8)), 8)
        column.flush()
        with pytest.raises(RuntimeError, match="after flush"):
            column.write((slice(0, 4), slice(0, 4)), live, samples)

        column2 = ShardColumn(layout, (slice(0, 8), slice(0, 8)), 8)
        column2.write((slice(0, 4), slice(0, 4)), live, samples)
        column2.abort()
        with pytest.raises(RuntimeError, match="after flush"):
            column2.write((slice(4, 8), slice(0, 4)), live, samples)


class TestShardColumnStreaming:
    """Streaming lifecycle, error propagation, and abort safety."""

    def test_streaming_multi_block_and_flush_roundtrip(self) -> None:
        """Streaming across multiple spatial blocks writes incrementally and commits on flush."""
        mem = ObstoreMemoryStore()
        arr = zarr.create_array(
            store=ZarrObjectStore(mem),
            shape=(8, 8, 96),
            chunks=(4, 4, 4),
            shards=(8, 8, 8),
            dtype=np.float32,
            fill_value=0.0,
            compressors=None,
            zarr_format=3,
        )
        layout = _open_layout(arr)
        rng = np.random.default_rng(11)
        samples_a = rng.standard_normal((16, 96)).astype(np.float32)
        samples_b = rng.standard_normal((16, 96)).astype(np.float32)
        live = np.nonzero(np.ones((4, 4), dtype=bool))

        with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 96) as column:
            column.write((slice(0, 4), slice(0, 4)), live, samples_a)
            # Writers opened lazily for all 12 time shards; nothing committed yet.
            assert all(w is not None for w in column._writers)
            column.write((slice(4, 8), slice(0, 4)), live, samples_b)
            assert all(w is not None for w in column._writers)
            column.flush()
            assert not column._writers

        assert_array_equal(arr[:4, :4, :], samples_a.reshape((4, 4, 96)))
        assert_array_equal(arr[4:8, :4, :], samples_b.reshape((4, 4, 96)))
        assert_array_equal(arr[:, 4:, :], np.zeros((8, 4, 96), dtype=np.float32))

    def test_payloads_are_bounded_across_chunk_boundaries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Splitting an encoded chunk must preserve byte offsets and limit each queued payload."""
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(2, 16),
            chunks=(2, 4),
            shards=(2, 16),
            dtype=np.float32,
            compressors=None,
            zarr_format=3,
        )
        layout = _open_layout(arr)
        sizes: list[int] = []
        write = _shard_writer._write_chunk_async

        async def record(writer: AsyncWritableFile, payload: bytearray) -> None:
            sizes.append(len(payload))
            await write(writer, payload)

        monkeypatch.setattr(_shard_writer, "SHARD_PAYLOAD_BYTES", 25)
        monkeypatch.setattr(_shard_writer, "_write_chunk_async", record)
        samples = np.arange(32, dtype=np.float32).reshape(2, 16)
        with ShardColumn(layout, (slice(0, 2),), 16) as column:
            column.write((slice(0, 2),), (np.arange(2),), samples)
            column.flush()
        assert max(sizes) <= 25
        assert sum(sizes) == samples.nbytes
        assert_array_equal(arr[:], samples)

    @pytest.mark.parametrize("fail_on", ["write", "close", "after_close"])
    def test_flush_failure_rolls_back_entire_column(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fail_on: Literal["write", "close", "after_close"],
    ) -> None:
        """A failed close may have published its own object, and a sibling may finish later."""
        mem = ObstoreMemoryStore()
        arr = zarr.create_array(
            store=ZarrObjectStore(mem),
            shape=(8, 8, 16),
            chunks=(4, 4, 4),
            shards=(8, 8, 8),
            dtype=np.float32,
            fill_value=0.0,
            compressors=None,
            zarr_format=3,
        )
        layout = _open_layout(arr)

        real_open = obstore.open_writer_async
        writers: list[_FailingAsyncWriter] = []

        def _wrapped_open(
            store: ObjectStore,
            path: str,
            *,
            buffer_size: int = 5 * 1024 * 1024,
            max_concurrency: int = 4,
        ) -> _FailingAsyncWriter:
            inner = real_open(store, path, buffer_size=buffer_size, max_concurrency=max_concurrency)
            w = _FailingAsyncWriter(inner, path, fail_suffix="c/0/0/0", fail_on=fail_on)
            writers.append(w)
            return w

        monkeypatch.setattr(obstore, "open_writer_async", _wrapped_open)
        live = np.nonzero(np.ones((4, 4), dtype=bool))
        with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 16) as column:
            column.write((slice(0, 4), slice(0, 4)), live, np.ones((16, 16), dtype=np.float32))
            with pytest.raises(RuntimeError, match=f"simulated {fail_on} failure"):
                column.flush()

        assert writers[0].closed == (fail_on == "after_close")
        assert writers[1].closed == (fail_on != "write")
        for key in ("c/0/0/0", "c/0/0/1"):
            with pytest.raises(FileNotFoundError):
                obstore.head(mem, key)

    def test_context_manager_abort_leaves_no_committed_shards(self, tmp_path: Path) -> None:
        """Exiting ``ShardColumn`` on an exception discards uncommitted shards atomically."""
        target = tmp_path / "aborted.zarr"
        arr = zarr.create_array(
            store=LocalStore(target),
            shape=(8, 8, 8),
            chunks=(4, 4, 4),
            shards=(8, 8, 8),
            dtype=np.float32,
            fill_value=0.0,
            compressors=None,
            zarr_format=3,
        )
        layout = _open_layout(arr)
        live = np.nonzero(np.ones((4, 4), dtype=bool))

        def _run_aborted_column() -> None:
            with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 8) as column:
                column.write((slice(0, 4), slice(0, 4)), live, np.ones((16, 8), dtype=np.float32))
                msg = "boom"
                raise ValueError(msg)

        with pytest.raises(ValueError, match="boom"):
            _run_aborted_column()

        assert not (target / "c" / "0" / "0" / "0").exists()

    def test_write_error_on_later_time_shard_does_not_commit_earlier_shard(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If time shard 1 failed its previous write, subsequent writes abort without committing shard 0."""
        mem = ObstoreMemoryStore()
        arr = zarr.create_array(
            store=ZarrObjectStore(mem),
            shape=(8, 8, 16),
            chunks=(4, 4, 4),
            shards=(8, 8, 8),
            dtype=np.float32,
            fill_value=0.0,
            compressors=None,
            zarr_format=3,
        )
        layout = _open_layout(arr)

        real_open = obstore.open_writer_async

        def _wrapped_open(
            store: ObjectStore,
            path: str,
            *,
            buffer_size: int = 5 * 1024 * 1024,
            max_concurrency: int = 4,
        ) -> _FailingAsyncWriter:
            inner = real_open(store, path, buffer_size=buffer_size, max_concurrency=max_concurrency)
            return _FailingAsyncWriter(inner, path, fail_suffix="c/0/0/1")

        monkeypatch.setattr(obstore, "open_writer_async", _wrapped_open)
        live = np.nonzero(np.ones((4, 4), dtype=bool))
        samples = np.ones((16, 16), dtype=np.float32)

        with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 16) as column:
            column.write((slice(0, 4), slice(0, 4)), live, samples)
            with pytest.raises(RuntimeError, match="simulated write failure"):
                column.write((slice(4, 8), slice(0, 4)), live, samples)

        for key in ("c/0/0/0", "c/0/0/1"):
            with pytest.raises(FileNotFoundError):
                obstore.head(mem, key)


class TestIngestPlanning:
    """Ingest worker planning and host RAM capping."""

    header_bytes = get_segy_standard(1).trace.header.itemsize

    def test_plan_ingest_unsharded_vs_sharded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``_plan_ingest`` chooses block vs shard units, tiling, and RAM-capped worker counts."""
        monkeypatch.setattr(
            blocked_io,
            "virtual_memory",
            lambda: SimpleNamespace(total=256 * 1024**3, available=200 * 1024**3),
        )
        unsharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(16, 16, 32),
            chunks=(8, 8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        plan_unsharded = blocked_io._plan_ingest(unsharded, import_cpus=8, trace_header_bytes=self.header_bytes)
        assert plan_unsharded.worker_chunks == (8, 8, 32)
        assert plan_unsharded.pool.total == 4
        assert plan_unsharded.pool.num_workers == 4
        assert plan_unsharded.pool.unit == "block"
        assert plan_unsharded.direct_write_layout is None

        sharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(16, 16, 32),
            chunks=(4, 4, 8),
            shards=(8, 8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        # By default sharded writes stay on standard fsspec/Zarr.
        plan_sharded_default = blocked_io._plan_ingest(sharded, import_cpus=8, trace_header_bytes=self.header_bytes)
        assert plan_sharded_default.worker_chunks == (8, 8, 32)
        assert plan_sharded_default.pool.total == 4
        assert plan_sharded_default.pool.num_workers == 4
        assert plan_sharded_default.pool.unit == "shard"
        assert plan_sharded_default.direct_write_layout is None

        plan_sharded_obstore = blocked_io._plan_ingest(
            sharded, import_cpus=8, trace_header_bytes=self.header_bytes, direct_shard_writes=True
        )
        assert plan_sharded_obstore.pool.unit == "shard"
        assert plan_sharded_obstore.direct_write_layout == ShardGeometry(
            (16, 16, 32), (4, 4, 8), (8, 8, 16), np.dtype("float32")
        )

        monkeypatch.setattr(blocked_io, "virtual_memory", lambda: SimpleNamespace(total=2**31, available=2**31))
        for array in (unsharded, sharded):
            plan = blocked_io._plan_ingest(
                array,
                import_cpus=8,
                trace_header_bytes=self.header_bytes,
                grid_map_bytes=512 * 1024**2,
                direct_shard_writes=array is sharded,
            )
            assert plan.pool.num_workers == 1

    def test_plan_ingest_obstore_warns_and_falls_back_when_ineligible(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Unsupported stores warn and fall back to standard Zarr writes."""
        unsupported = zarr.create_array(
            store=ZarrMemoryStore(),
            shape=(16, 16, 32),
            chunks=(4, 4, 8),
            shards=(8, 8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_layout"):
            plan_unsupported = blocked_io._plan_ingest(
                unsupported, import_cpus=4, trace_header_bytes=self.header_bytes, direct_shard_writes=True
            )
        assert plan_unsupported.direct_write_layout is None
        assert "obstore-compatible Zarr store" in caplog.text
        assert "falling back to standard Zarr writes" in caplog.text

    @staticmethod
    def _make_spec(
        chunks: tuple[int, ...],
        shards: tuple[int, ...],
        dtype: str = "float32",
    ) -> _shard_layout.ShardCodecSpec:
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=shards,
            chunks=chunks,
            shards=shards,
            dtype=np.dtype(dtype),
            zarr_format=3,
        )
        spec = ShardCodecSpec.from_array(arr)
        assert spec is not None
        return spec

    def test_bounds_workers_under_tight_memory(self) -> None:
        """High per-worker memory caps requested workers against available RAM."""
        memory = SimpleNamespace(total=4 * 1024**3, available=2 * 1024**3)
        spec = self._make_spec((128, 128, 128), (256, 256, 256))
        worker_bytes = blocked_io._direct_shard_worker_bytes(spec, (256, 256, 1000), self.header_bytes)
        bounded = memory_bounded_worker_count(16, worker_bytes, memory=memory, label="sharded import")
        assert 1 <= bounded < 16

    def test_trace_header_width_scales_with_read_batch(self) -> None:
        """Both the trace buffer and the uncapped read window include each header."""
        spec = self._make_spec((2, 2, 4), (4, 4, 8))
        block = spec.shard_shape
        width = self.header_bytes
        dense = blocked_io._dense_worker_bytes(block, spec.dtype, width)
        streaming = blocked_io._direct_shard_worker_bytes(spec, block, width)

        assert blocked_io._dense_worker_bytes(block, spec.dtype, 2 * width) - dense == 2 * 16 * width
        assert blocked_io._direct_shard_worker_bytes(spec, block, 2 * width) - streaming == 2 * 4 * width

    def test_returns_at_least_one_worker_even_if_budget_tiny(self) -> None:
        """Even under extreme memory pressure, at least one worker runs."""
        memory = SimpleNamespace(total=256 * 1024**2, available=128 * 1024**2)
        assert memory_bounded_worker_count(8, 2 * 1024**3, memory=memory, label="sharded import") == 1

    def test_direct_shard_worker_bytes_fits_streaming_budget(self) -> None:
        """Streaming per-worker memory is bounded by part buffers and fits 16 workers on 32 GiB RAM."""
        spec = self._make_spec((128, 128, 128), (256, 256, 256))
        worker_bytes = blocked_io._direct_shard_worker_bytes(spec, (256, 256, 3601), self.header_bytes)
        dense_bytes = blocked_io._dense_worker_bytes((256, 256, 3601), spec.dtype, self.header_bytes)
        assert worker_bytes < dense_bytes // 3
        assert 16 * worker_bytes <= int(32 * 1024**3 * WORKER_MEMORY_TOTAL_FRACTION)

        # Same traces and index entries, but one writer instead of 15.
        single_writer_spec = self._make_spec((128, 128, 128), (256, 256, 15 * 256))
        single_writer_bytes = blocked_io._direct_shard_worker_bytes(
            single_writer_spec, (256, 256, 3601), self.header_bytes
        )
        multipart = _shard_writer.SHARD_STREAM_BUFFER_BYTES * (1 + _shard_writer.SHARD_WRITE_CONCURRENCY)
        assert worker_bytes - single_writer_bytes >= 14 * (multipart + _shard_writer.SHARD_PAYLOAD_BYTES)

        # Clamping spatial inner chunks to effective worker block prevents overestimating small datasets.
        small_bytes = blocked_io._direct_shard_worker_bytes(spec, (8, 8, 1000), self.header_bytes)
        full_chunk_bytes = blocked_io._direct_shard_worker_bytes(spec, (128, 128, 1000), self.header_bytes)
        assert small_bytes < full_chunk_bytes

    def test_blosc_threads_absorb_spare_cores_when_throttled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Spare CPU cores are assigned to C-Blosc (capped at 4) when workers < import_cpus."""
        sharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(512, 512, 1024),
            chunks=(128, 128, 128),
            shards=(256, 256, 256),
            dtype=np.float32,
            zarr_format=3,
        )
        # 4 shards on 16 CPUs -> 4 workers, 4 Blosc threads each (4 * 4 = 16).
        monkeypatch.setattr(
            blocked_io,
            "virtual_memory",
            lambda: SimpleNamespace(total=256 * 1024**3, available=200 * 1024**3),
        )
        plan_small = blocked_io._plan_ingest(sharded, import_cpus=16, trace_header_bytes=self.header_bytes)
        assert plan_small.pool.num_workers == 4
        assert plan_small.pool.blosc_threads == 4

        # Tight RAM -> 1 worker on 16 CPUs -> capped at 4 Blosc threads.
        monkeypatch.setattr(
            blocked_io,
            "virtual_memory",
            lambda: SimpleNamespace(total=512 * 1024**2, available=256 * 1024**2),
        )
        plan_tight = blocked_io._plan_ingest(sharded, import_cpus=16, trace_header_bytes=self.header_bytes)
        assert plan_tight.pool.num_workers == 1
        assert plan_tight.pool.blosc_threads == MAX_BLOSC_THREADS_PER_WORKER

        # Unthrottled full pool -> 1 Blosc thread per worker.
        assert blosc_threads_per_worker(total_cpus=16, num_workers=16) == 1

    def test_mdio_sharded_dataset_uses_direct_shard_layout(self, tmp_path: Path) -> None:
        """CI guard: default MDIO sharded datasets must stay on the fast ShardLayout path."""
        template = Seismic3DPostStackTemplate("time")
        template.full_chunk_shape = (4, 4, 8)
        template.full_shard_shape = (8, 8, 16)
        schema = SchemaResolver().resolve(template)
        mdio_ds = build_mdio_dataset(schema=schema, sizes=(8, 8, 16))
        xr_ds = to_xarray_dataset(mdio_ds)
        out = UPath(tmp_path / "mdio_sharded.zarr")
        to_mdio(xr_ds, output_path=out, mode="w", compute=False)

        grp = zarr.open_group(out.as_posix(), mode="r")
        layout = _open_layout(grp.get_array("amplitude"))
        assert layout.spec.chunk_shape == (4, 4, 8)
        assert layout.spec.shard_shape == (8, 8, 16)

    def test_shard_column_rejects_misaligned_or_wrong_rank_slices(self) -> None:
        """ShardColumn validates spatial slice rank and shard-boundary alignment."""
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(16, 16, 16),
            chunks=(4, 4, 8),
            shards=(8, 8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        layout = _open_layout(arr)

        with pytest.raises(ValueError, match="expected 2 spatial slices"):
            ShardColumn(layout, (slice(0, 8),), 16)
        with pytest.raises(ValueError, match="multiple of shard extent 8"):
            ShardColumn(layout, (slice(4, 12), slice(0, 8)), 16)

    def test_from_array_warns_on_sharded_fallback(self, caplog: pytest.LogCaptureFixture) -> None:
        """Explicitly sharded arrays that fall back to dense writes emit a warning."""
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8, 8),
            chunks=(8, 8, 8),
            dtype=np.float32,
            serializer=ShardingCodec(chunk_shape=(4, 4, 4), index_location="start"),
            compressors=None,
            zarr_format=3,
        )
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_layout"):
            assert ShardCodecSpec.from_array(arr) is None
        assert any("falling back to standard Zarr writes" in rec.message for rec in caplog.records)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_layout"):
            assert ShardCodecSpec.from_array(arr, read_only=True) is None
        assert any("falling back to standard Zarr reads" in rec.message for rec in caplog.records)

    def test_staging_preserves_caller_owned_grid_and_coordinates(self, tmp_path: Path) -> None:
        """The pipeline owns the grid and coordinates until the staged mask is written."""
        template = Seismic3DPostStackTemplate("time")
        template.full_chunk_shape = (4, 4, 8)
        schema = SchemaResolver().resolve(template)
        dims = [
            Dimension(coords=np.arange(4, dtype=np.int32), name="inline"),
            Dimension(coords=np.arange(4, dtype=np.int32), name="crossline"),
            Dimension(coords=np.arange(8, dtype=np.int32), name="time"),
        ]
        grid = Grid(dims=dims)
        dtype = np.dtype([("inline", "<i4"), ("crossline", "<i4"), ("cdp_x", "<i4"), ("cdp_y", "<i4")])
        headers = np.zeros(16, dtype=dtype)
        il, xl = np.meshgrid(np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int32), indexing="ij")
        headers["inline"] = il.ravel()
        headers["crossline"] = xl.ravel()
        headers["cdp_x"] = il.ravel() * 10
        headers["cdp_y"] = xl.ravel() * 10
        grid.build_map(headers)

        non_dim_coords = extract_non_dim_coords(schema, headers)
        assert set(non_dim_coords) == {"cdp_x", "cdp_y"}
        mdio_ds = build_mdio_dataset(schema=schema, sizes=grid.shape)
        file_info = SegyFileInfo(
            num_traces=16,
            sample_labels=np.arange(8, dtype=np.int32),
            text_header="\n".join([" " * 80] * 40),
            binary_header_dict={},
            raw_binary_headers=b"\x00" * 400,
            coordinate_scalar=1,
        )

        stage_mdio(
            mdio_ds=mdio_ds,
            grid=grid,
            non_dim_coords=non_dim_coords,
            file_info=file_info,
            output_path=UPath(tmp_path / "release_test.mdio"),
        )
        assert set(non_dim_coords) == {"cdp_x", "cdp_y"}
        assert grid.live_mask is not None
        staged = zarr.open_group(tmp_path / "release_test.mdio", mode="r")
        assert_array_equal(staged.get_array("trace_mask")[:], grid.live_mask[:])

    @pytest.mark.parametrize("read_only", [True, False])
    def test_rejects_drift_in_eligible_shard_layout(self, *, read_only: bool) -> None:
        """Both directions reject a different but still eligible array before opening the store."""
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(16, 32),
            chunks=(4, 4),
            shards=(8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        spec = ShardCodecSpec.from_array(arr, read_only=read_only)
        assert spec is not None
        planned = spec.geometry
        for stale in (
            replace(planned, shape=(32, 32)),
            replace(planned, chunk_shape=(2, 4)),
            replace(planned, shard_shape=(16, 16)),
            replace(planned, dtype=np.dtype("float64")),
        ):
            with pytest.raises(RuntimeError, match="Shard layout changed"):
                ShardLayout.open(arr, stale, read_only=read_only)

    def test_writer_fallback_preserves_direct_reader(self, tmp_path: Path) -> None:
        """An unsupported shard index makes only the output writer fall back to Zarr."""
        output = UPath(tmp_path / "start-indexed.zarr")
        group = zarr.open_group(output.path, mode="w", zarr_format=3)
        group.create_array(
            "amplitude",
            shape=(4, 8),
            chunks=(4, 8),
            serializer=ShardingCodec(chunk_shape=(2, 4), index_location="start"),
            compressors=None,
            dtype=np.float32,
        )
        grid_map = zarr.create_array(store=None, shape=(4,), dtype=np.uint32, fill_value=np.iinfo(np.uint32).max)
        with patch.object(_workers, "SegyFileWrapper") as reader:
            blocked_io.to_zarr(
                segy_file_kwargs={
                    "url": "input.sgy",
                    "spec": get_segy_standard(1),
                    "settings": SegyFileSettings(storage_backend="obstore"),
                    "header_overrides": None,
                },
                output_path=output,
                grid_map=grid_map,
                data_variable_name="amplitude",
                direct_shard_writes=True,
            )
        assert reader.call_args.kwargs["settings"].storage_backend == "obstore"

    def test_trace_worker_fails_fast_when_obstore_array_ineligible(self, tmp_path: Path) -> None:
        """A planned direct writer must not fall back silently, even with a standard reader."""
        store_dir = tmp_path / "unsharded.zarr"
        grp = zarr.open_group(store_dir, mode="w")
        grp.create_array("amplitude", shape=(4, 4, 8), chunks=(2, 2, 4), dtype=np.float32)
        grid_map = zarr.create_array(store=ZarrMemoryStore(), shape=(4, 4), chunks=(4, 4), dtype=np.uint32)

        with pytest.raises(IneligibleShardLayoutError, match="amplitude.*is unsharded"):
            build_trace_worker_state(
                TraceWorkerConfig(
                    segy_file_kwargs={"url": "in.sgy", "spec": None, "settings": None, "header_overrides": None},
                    output_path=str(store_dir),
                    storage_options=None,
                    use_consolidated=False,
                    data_variable_name="amplitude",
                    grid_map=grid_map,
                    direct_write_layout=ShardGeometry((4, 4, 8), (2, 2, 4), (4, 4, 8), np.dtype("float32")),
                )
            )
