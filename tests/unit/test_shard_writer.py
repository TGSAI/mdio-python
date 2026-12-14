"""Unit tests for ``obstore``-backed streaming Zarr v3 ``ShardLayout``/``ShardColumn`` and planning."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import obstore
import pytest
import zarr
from numpy.testing import assert_array_equal
from obstore.store import MemoryStore as ObstoreMemoryStore
from upath import UPath
from zarr.codecs import BloscCodec
from zarr.codecs import BytesCodec
from zarr.codecs import ShardingCodec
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
from mdio.ingestion.segy.serializer import serialize_to_mdio
from mdio.segy import _obstore
from mdio.segy import _shard_writer
from mdio.segy import blocked_io
from mdio.segy._pool import MAX_BLOSC_THREADS_PER_WORKER
from mdio.segy._pool import WORKER_MEMORY_TOTAL_FRACTION
from mdio.segy._pool import blosc_threads_per_worker
from mdio.segy._pool import memory_bounded_worker_count
from mdio.segy._shard_writer import ShardColumn
from mdio.segy._shard_writer import ShardLayout
from mdio.segy._workers import trace_worker_init
from mdio.segy.file import SegyFileInfo

if TYPE_CHECKING:
    from pathlib import Path

    from obstore import AsyncWritableFile
    from obstore.store import ObjectStore
    from zarr.abc.store import Store


def _make_store(store_kind: str, tmp_path: Path) -> Store:
    if store_kind == "local":
        return LocalStore(tmp_path / "local.zarr")
    if store_kind == "obstore_memory":
        return ZarrObjectStore(ObstoreMemoryStore())
    if store_kind == "fsspec_local":
        target = tmp_path / "fsspec_local.zarr"
        target.mkdir(parents=True, exist_ok=True)
        return FsspecStore.from_url(str(target), storage_options={"auto_mkdir": True})
    msg = f"Unknown store_kind: {store_kind}"
    raise ValueError(msg)


class _FailingAsyncWriter:
    """Test double for ``obstore.AsyncWritableFile`` that fails on a target key suffix."""

    def __init__(self, inner: AsyncWritableFile, path: str, *, fail_suffix: str, delay: float = 0.005) -> None:
        self._inner = inner
        self._path = path
        self._fail_suffix = fail_suffix
        self._delay = delay
        self.closed = False

    async def write(self, data: bytes | bytearray) -> int:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._path.endswith(self._fail_suffix):
            msg = f"simulated write failure on {self._path}"
            raise RuntimeError(msg)
        return int(await self._inner.write(data))

    async def close(self) -> None:
        await self._inner.close()
        self.closed = True


class TestShardColumnStoreAgnostic:
    """Store-agnostic streaming shard assembly across LocalStore, ObjectStore, and FsspecStore."""

    @pytest.mark.parametrize("store_kind", ["local", "obstore_memory", "fsspec_local"])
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
        layout = ShardLayout.from_array(arr)
        assert layout is not None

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
                    for idx, block in enumerate(live_blocks):
                        sub = region[block]
                        live_mask = np.any(sub != 0.0, axis=-1)
                        live = np.nonzero(live_mask)
                        column.write(block, live, sub[live_mask], finalize=(idx == len(live_blocks) - 1))
                    column.flush()

        assert_array_equal(arr[:], expected)
        if store_kind == "local":
            # Empty shard (1, 1, 1) must never be written to disk.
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
        layout = ShardLayout.from_array(arr)
        assert layout is not None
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
        assert ShardLayout.from_array(unsharded) is None
        with pytest.raises(ImportError, match=r"multidimio\[sharding\]"):
            ShardLayout.from_array(sharded)

    def test_unsupported_store_raises_type_error(self) -> None:
        """Stores unsupported by ``obstore`` (such as Zarr's ``MemoryStore``) raise ``TypeError``."""
        arr = zarr.create_array(
            store=ZarrMemoryStore(),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        with pytest.raises(TypeError, match="obstore-compatible Zarr store"):
            ShardLayout.from_array(arr)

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
        assert ShardLayout.from_array(unsharded) is None

        start_indexed = zarr.create_array(
            store=LocalStore(tmp_path / "start_idx.zarr"),
            shape=(8, 8),
            chunks=(8, 8),
            dtype=np.float32,
            serializer=ShardingCodec(chunk_shape=(4, 4), index_location="start"),
            zarr_format=3,
        )
        assert ShardLayout.from_array(start_indexed) is None

        fortran_order = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            config={"order": "F"},
            zarr_format=3,
        )
        assert ShardLayout.from_array(fortran_order) is None

        valid_sharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8),
            chunks=(4, 4),
            shards=(8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        assert ShardLayout.from_array(valid_sharded) is not None

        monkeypatch.setattr(_shard_writer, "_ZARR_INTERNALS_AVAILABLE", False)
        assert ShardLayout.from_array(valid_sharded) is None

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

        monkeypatch.setattr(_shard_writer, "evolve_codecs", _broken_evolve)
        assert ShardLayout.from_array(valid_sharded) is None

    def test_write_after_flush_or_finalize_raises(self) -> None:
        """Writing to a ``ShardColumn`` after ``flush()`` or ``finalize=True`` raises."""
        arr = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(8, 8, 8),
            chunks=(4, 4, 4),
            shards=(8, 8, 8),
            dtype=np.float32,
            zarr_format=3,
        )
        layout = ShardLayout.from_array(arr)
        assert layout is not None
        live = np.nonzero(np.ones((4, 4), dtype=bool))
        samples = np.ones((16, 8), dtype=np.float32)

        column = ShardColumn(layout, (slice(0, 8), slice(0, 8)), 8)
        column.flush()
        with pytest.raises(RuntimeError, match="after flush"):
            column.write((slice(0, 4), slice(0, 4)), live, samples)

        column2 = ShardColumn(layout, (slice(0, 8), slice(0, 8)), 8)
        column2.write((slice(0, 4), slice(0, 4)), live, samples, finalize=True)
        with pytest.raises(RuntimeError, match="after flush"):
            column2.write((slice(4, 8), slice(0, 4)), live, samples)
        column2.flush()

    def test_fsspec_url_and_options_translation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cloud ``FsspecStore`` protocols (S3, GCS, Azure) and storage options map cleanly."""
        captured: list[tuple[str, dict[str, object]]] = []

        def _fake_from_url(url: str, **kwargs: object) -> ObstoreMemoryStore:
            captured.append((url, kwargs))
            return ObstoreMemoryStore()

        monkeypatch.setattr(obstore.store, "from_url", _fake_from_url)

        s3_like = SimpleNamespace(
            path="my-bucket/prefix/ds.mdio",
            fs=SimpleNamespace(
                protocol=("s3", "s3a"),
                storage_options={
                    "anon": True,
                    "requester_pays": True,
                    "client_kwargs": {
                        "endpoint_url": "http://localhost:9000",
                        "region_name": "us-east-2",
                        "verify": False,
                    },
                },
            ),
        )
        _obstore._obstore_from_fsspec(s3_like)  # type: ignore[arg-type]

        gcs_like = SimpleNamespace(
            path="/gcs-bucket/ds.mdio",
            fs=SimpleNamespace(protocol=("gcs", "gs"), storage_options={"token": "/path/to/sa.json"}),
        )
        _obstore._obstore_from_fsspec(gcs_like)  # type: ignore[arg-type]

        gcs_adc = SimpleNamespace(
            path="gcs-bucket/adc.mdio",
            fs=SimpleNamespace(
                protocol=("gcs", "gs"),
                storage_options={"token": "google_default", "endpoint_url": "http://localhost:4443"},
            ),
        )
        _obstore._obstore_from_fsspec(gcs_adc)  # type: ignore[arg-type]

        azure_like = SimpleNamespace(
            path="container/ds.mdio",
            fs=SimpleNamespace(
                protocol=("abfs", "abfss"),
                storage_options={"account_name": "acct", "sas_token": "sv=2024", "use_emulator": True},
            ),
        )
        _obstore._obstore_from_fsspec(azure_like)  # type: ignore[arg-type]

        assert captured == [
            (
                "s3://my-bucket/prefix/ds.mdio",
                {
                    "endpoint": "http://localhost:9000",
                    "region": "us-east-2",
                    "skip_signature": True,
                    "request_payer": True,
                    "client_options": {"allow_http": True, "allow_invalid_certificates": True},
                },
            ),
            ("gs://gcs-bucket/ds.mdio", {"service_account": "/path/to/sa.json"}),
            (
                "gs://gcs-bucket/adc.mdio",
                {"base_url": "http://localhost:4443", "client_options": {"allow_http": True}},
            ),
            (
                "abfs://container/ds.mdio",
                {"account_name": "acct", "sas_key": "sv=2024", "use_emulator": True},
            ),
        ]

        # Unsupported fsspec options / memory store raise TypeError instead of silently dropping credentials.
        s3_profile = SimpleNamespace(
            path="my-bucket/ds.mdio",
            fs=SimpleNamespace(protocol=("s3",), storage_options={"profile": "custom"}),
        )
        with pytest.raises(TypeError, match="profile"):
            _obstore._obstore_from_fsspec(s3_profile)  # type: ignore[arg-type]

        # Supported S3 s3_additional_kwargs and config_kwargs translate cleanly; unsupported keys fail fast.
        captured.clear()
        s3_extra = SimpleNamespace(
            path="my-bucket/sse#1?.mdio",
            fs=SimpleNamespace(
                protocol=("s3",),
                storage_options={
                    "client_kwargs": {
                        "aws_access_key_id": "AKIA",
                        "aws_secret_access_key": "SECRET",
                        "aws_session_token": "TOK",
                        "use_ssl": False,
                    },
                    "s3_additional_kwargs": {
                        "ServerSideEncryption": "aws:kms",
                        "SSEKMSKeyId": "alias/my-key",
                        "RequestPayer": "requester",
                    },
                    "config_kwargs": {
                        "signature_version": "unsigned",
                        "s3": {"addressing_style": "virtual"},
                    },
                },
            ),
        )
        _obstore._obstore_from_fsspec(s3_extra)  # type: ignore[arg-type]
        assert captured == [
            (
                "s3://my-bucket/sse%231%3F.mdio",
                {
                    "access_key_id": "AKIA",
                    "secret_access_key": "SECRET",
                    "session_token": "TOK",
                    "server_side_encryption": "aws:kms",
                    "sse_kms_key_id": "alias/my-key",
                    "request_payer": True,
                    "skip_signature": True,
                    "virtual_hosted_style_request": True,
                    "client_options": {"allow_http": True},
                },
            ),
        ]

        s3_acl = SimpleNamespace(
            path="my-bucket/acl.mdio",
            fs=SimpleNamespace(
                protocol=("s3",),
                storage_options={"s3_additional_kwargs": {"ACL": "bucket-owner-full-control"}},
            ),
        )
        with pytest.raises(TypeError, match="ACL"):
            _obstore._obstore_from_fsspec(s3_acl)  # type: ignore[arg-type]

        s3_bad_cfg = SimpleNamespace(
            path="my-bucket/cfg.mdio",
            fs=SimpleNamespace(
                protocol=("s3",),
                storage_options={"config_kwargs": {"connect_timeout": 30}},
            ),
        )
        with pytest.raises(TypeError, match="connect_timeout"):
            _obstore._obstore_from_fsspec(s3_bad_cfg)  # type: ignore[arg-type]

        s3_client_cfg = SimpleNamespace(
            path="my-bucket/cfg.mdio",
            fs=SimpleNamespace(
                protocol=("s3",),
                storage_options={"client_kwargs": {"proxies": {"https": "http://proxy:8080"}}},
            ),
        )
        with pytest.raises(TypeError, match="proxies"):
            _obstore._obstore_from_fsspec(s3_client_cfg)  # type: ignore[arg-type]

        gcs_req_pays = SimpleNamespace(
            path="gcs-bucket/ds.mdio",
            fs=SimpleNamespace(protocol=("gs",), storage_options={"requester_pays": True}),
        )
        with pytest.raises(TypeError, match="requester_pays"):
            _obstore._obstore_from_fsspec(gcs_req_pays)  # type: ignore[arg-type]

        azure_conn_str = SimpleNamespace(
            path="container/ds.mdio",
            fs=SimpleNamespace(
                protocol=("az",), storage_options={"connection_string": "DefaultEndpointsProtocol=https"}
            ),
        )
        with pytest.raises(TypeError, match="connection_string"):
            _obstore._obstore_from_fsspec(azure_conn_str)  # type: ignore[arg-type]

        mem_store = SimpleNamespace(
            path="/vol.mdio",
            fs=SimpleNamespace(protocol="memory", storage_options={}),
        )
        with pytest.raises(TypeError, match="MemoryFileSystem"):
            _obstore._obstore_from_fsspec(mem_store)  # type: ignore[arg-type]


class TestShardColumnStreaming:
    """Streaming lifecycle, error propagation, and abort safety."""

    def test_streaming_multi_block_and_finalize_roundtrip(self) -> None:
        """Streaming across multiple spatial blocks writes incrementally without buffering full shards."""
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
        layout = ShardLayout.from_array(arr)
        assert layout is not None
        rng = np.random.default_rng(11)
        samples_a = rng.standard_normal((16, 96)).astype(np.float32)
        samples_b = rng.standard_normal((16, 96)).astype(np.float32)
        live = np.nonzero(np.ones((4, 4), dtype=bool))

        with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 96) as column:
            column.write((slice(0, 4), slice(0, 4)), live, samples_a)
            # Writers opened lazily for all 12 time shards; nothing committed yet.
            assert all(w is not None for w in column._writers)
            column.write((slice(4, 8), slice(0, 4)), live, samples_b, finalize=True)
            # Finalize handed off all writers and index tables immediately.
            assert all(w is None for w in column._writers)
            column.flush()

        assert_array_equal(arr[:4, :4, :], samples_a.reshape((4, 4, 96)))
        assert_array_equal(arr[4:8, :4, :], samples_b.reshape((4, 4, 96)))
        assert_array_equal(arr[:, 4:, :], np.zeros((8, 4, 96), dtype=np.float32))

    def test_flush_failure_propagates_and_does_not_commit_failed_shard(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed shard stream does not commit the failed shard and propagates the error."""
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
        layout = ShardLayout.from_array(arr)
        assert layout is not None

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
            w = _FailingAsyncWriter(inner, path, fail_suffix="c/0/0/1")
            writers.append(w)
            return w

        monkeypatch.setattr(obstore, "open_writer_async", _wrapped_open)
        live = np.nonzero(np.ones((4, 4), dtype=bool))
        with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 16) as column:
            column.write((slice(0, 4), slice(0, 4)), live, np.ones((16, 16), dtype=np.float32))
            with pytest.raises(RuntimeError, match="simulated write failure"):
                column.flush()

        assert any(w._path == "c/0/0/1" and not w.closed for w in writers)
        with pytest.raises(FileNotFoundError):
            obstore.head(mem, "c/0/0/1")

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
        layout = ShardLayout.from_array(arr)
        assert layout is not None
        live = np.nonzero(np.ones((4, 4), dtype=bool))

        def _run_aborted_column() -> None:
            with ShardColumn(layout, (slice(0, 8), slice(0, 8)), 8) as column:
                column.write((slice(0, 4), slice(0, 4)), live, np.ones((16, 8), dtype=np.float32))
                msg = "boom"
                raise ValueError(msg)

        with pytest.raises(ValueError, match="boom"):
            _run_aborted_column()

        assert not (target / "c" / "0" / "0" / "0").exists()

    def test_finalize_error_on_later_time_shard_does_not_commit_earlier_shard(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If time shard 1 failed its previous write, finalize=True does not commit time shard 0."""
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
        layout = ShardLayout.from_array(arr)
        assert layout is not None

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
                column.write((slice(4, 8), slice(0, 4)), live, samples, finalize=True)

        # Neither time shard 0 nor time shard 1 should have been committed.
        for key in ("c/0/0/0", "c/0/0/1"):
            with pytest.raises(FileNotFoundError):
                obstore.head(mem, key)


class TestIngestPlanning:
    """Ingest worker planning and host RAM capping."""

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
        plan_unsharded = blocked_io._plan_ingest(unsharded, import_cpus=8)
        assert plan_unsharded.worker_chunks == (8, 8, 32)
        assert plan_unsharded.num_blocks == 4
        assert plan_unsharded.num_workers == 4
        assert plan_unsharded.unit == "block"
        assert plan_unsharded.use_obstore is False

        sharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(16, 16, 32),
            chunks=(4, 4, 8),
            shards=(8, 8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        # Default (use_obstore=False) keeps sharded writes on standard fsspec/Zarr.
        plan_sharded_default = blocked_io._plan_ingest(sharded, import_cpus=8)
        assert plan_sharded_default.worker_chunks == (8, 8, 32)
        assert plan_sharded_default.num_blocks == 4
        assert plan_sharded_default.num_workers == 4
        assert plan_sharded_default.unit == "shard"
        assert plan_sharded_default.use_obstore is False

        plan_sharded_obstore = blocked_io._plan_ingest(sharded, import_cpus=8, use_obstore=True)
        assert plan_sharded_obstore.unit == "shard"
        assert plan_sharded_obstore.use_obstore is True

    def test_plan_ingest_obstore_warns_and_falls_back_when_ineligible(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Requesting obstore on unsharded or unsupported stores warns and falls back to fsspec."""
        unsharded = zarr.create_array(
            store=ZarrObjectStore(ObstoreMemoryStore()),
            shape=(16, 16, 32),
            chunks=(8, 8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        with caplog.at_level(logging.WARNING, logger="mdio.segy.blocked_io"):
            plan = blocked_io._plan_ingest(unsharded, import_cpus=4, use_obstore=True)
        assert plan.use_obstore is False
        assert any("working on this implementation" in rec.message for rec in caplog.records)

        caplog.clear()
        unsupported = zarr.create_array(
            store=ZarrMemoryStore(),
            shape=(16, 16, 32),
            chunks=(4, 4, 8),
            shards=(8, 8, 16),
            dtype=np.float32,
            zarr_format=3,
        )
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_writer"):
            plan_unsupported = blocked_io._plan_ingest(unsupported, import_cpus=4, use_obstore=True)
        assert plan_unsupported.use_obstore is False
        assert any("falling back to standard fsspec path" in rec.message for rec in caplog.records)

    def test_bounds_workers_under_tight_memory(self) -> None:
        """High per-worker memory caps requested workers against available RAM."""
        memory = SimpleNamespace(total=4 * 1024**3, available=2 * 1024**3)
        worker_bytes = blocked_io._direct_shard_worker_bytes(
            worker_block=(256, 256, 1000),
            dtype=np.dtype("float32"),
            inner_chunks=(128, 128, 128),
            shards=(256, 256, 256),
        )
        bounded = memory_bounded_worker_count(16, worker_bytes, memory=memory, label="sharded import")
        assert 1 <= bounded < 16

    def test_returns_at_least_one_worker_even_if_budget_tiny(self) -> None:
        """Even under extreme memory pressure, at least one worker runs."""
        memory = SimpleNamespace(total=256 * 1024**2, available=128 * 1024**2)
        assert memory_bounded_worker_count(8, 2 * 1024**3, memory=memory, label="sharded import") == 1

    def test_direct_shard_worker_bytes_fits_streaming_budget(self) -> None:
        """Streaming per-worker memory is bounded by part buffers and fits 16 workers on 32 GiB RAM."""
        worker_bytes = blocked_io._direct_shard_worker_bytes(
            worker_block=(256, 256, 3601),
            dtype=np.dtype("float32"),
            inner_chunks=(128, 128, 128),
            shards=(256, 256, 256),
        )
        dense_bytes = blocked_io._dense_worker_bytes((256, 256, 3601), np.dtype("float32"))
        assert worker_bytes < dense_bytes // 3
        assert 16 * worker_bytes <= int(32 * 1024**3 * WORKER_MEMORY_TOTAL_FRACTION)

        # Clamping spatial inner chunks to effective worker block prevents overestimating small datasets.
        small_bytes = blocked_io._direct_shard_worker_bytes(
            worker_block=(8, 8, 1000),
            dtype=np.dtype("float32"),
            inner_chunks=(128, 128, 128),
            shards=(256, 256, 256),
        )
        full_chunk_bytes = blocked_io._direct_shard_worker_bytes(
            worker_block=(128, 128, 1000),
            dtype=np.dtype("float32"),
            inner_chunks=(128, 128, 128),
            shards=(256, 256, 256),
        )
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
        plan_small = blocked_io._plan_ingest(sharded, import_cpus=16)
        assert plan_small.num_workers == 4
        assert plan_small.blosc_threads == 4

        # Tight RAM -> 1 worker on 16 CPUs -> capped at 4 Blosc threads.
        monkeypatch.setattr(
            blocked_io,
            "virtual_memory",
            lambda: SimpleNamespace(total=512 * 1024**2, available=256 * 1024**2),
        )
        plan_tight = blocked_io._plan_ingest(sharded, import_cpus=16)
        assert plan_tight.num_workers == 1
        assert plan_tight.blosc_threads == MAX_BLOSC_THREADS_PER_WORKER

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
        layout = ShardLayout.from_array(grp["amplitude"])
        assert layout is not None
        assert layout.chunk_shape == (4, 4, 8)
        assert layout.shard_shape == (8, 8, 16)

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
        layout = ShardLayout.from_array(arr)
        assert layout is not None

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
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_writer"):
            assert ShardLayout.from_array(arr) is None
        assert any("falling back to standard Zarr writes" in rec.message for rec in caplog.records)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_writer"):
            assert ShardLayout.from_array(arr, read_only=True) is None
        assert any("falling back to standard Zarr reads" in rec.message for rec in caplog.records)

    def test_serialize_releases_parent_intermediates_before_to_zarr(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``serialize_to_mdio`` clears ``non_dim_coords`` and ``grid.live_mask`` before ``to_zarr``."""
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

        observed: dict[str, Any] = {}

        def _fake_to_zarr(**kwargs: object) -> None:
            observed["live_mask"] = grid.live_mask
            observed["non_dim_coords_len"] = len(non_dim_coords)
            observed["passed_dataset"] = "dataset" in kwargs

        monkeypatch.setattr(blocked_io, "to_zarr", _fake_to_zarr)
        serialize_to_mdio(
            mdio_ds=mdio_ds,
            grid=grid,
            non_dim_coords=non_dim_coords,
            schema=schema,
            file_info=file_info,
            segy_file_kwargs={},  # type: ignore[typeddict-item]
            output_path=UPath(tmp_path / "release_test.mdio"),
        )
        assert observed == {"live_mask": None, "non_dim_coords_len": 0, "passed_dataset": False}

    def test_trace_worker_init_fails_fast_when_obstore_array_ineligible(self, tmp_path: Path) -> None:
        """Workers refuse silent fallback to dense Zarr writes when ``use_obstore=True`` fails."""
        store_dir = tmp_path / "unsharded.zarr"
        grp = zarr.open_group(store_dir, mode="w")
        grp.create_array("amplitude", shape=(4, 4, 8), chunks=(2, 2, 4), dtype=np.float32)
        grid_map = zarr.create_array(store=ZarrMemoryStore(), shape=(4, 4), chunks=(4, 4), dtype=np.uint32)

        with pytest.raises(RuntimeError, match="obstore-eligible sharded Zarr v3 array"):
            trace_worker_init(
                segy_file_kwargs={},  # type: ignore[typeddict-item]
                output_path=str(store_dir),
                storage_options=None,
                use_consolidated=False,
                data_variable_name="amplitude",
                grid_map=grid_map,
                use_obstore=True,
            )
