"""Integration parity and fallback tests for ``obstore``-backed streaming SEG-Y export."""

from __future__ import annotations

import hashlib
import logging
import os
from importlib.util import find_spec
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
import zarr
from segy.factory import SegyFactory
from segy.schema import HeaderField
from segy.schema import ScalarType
from segy.standards import SegyStandard
from segy.standards import get_segy_standard
from upath import UPath

from mdio import mdio_to_segy
from mdio import segy_to_mdio
from mdio.builder.schemas.v1.stats import SummaryStatistics
from mdio.builder.template_registry import TemplateRegistry
from mdio.segy import _cloud_export
from mdio.segy import _shard_reader
from mdio.segy._obstore import get_obstore
from mdio.segy._shard_exporter import try_stream_to_segy

try:
    import distributed
except ImportError:
    distributed = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from pathlib import Path
    from typing import Literal

    from segy.schema import SegySpec

_REQUIRES_OBSTORE = pytest.mark.skipif(find_spec("obstore") is None, reason="requires optional 'obstore' dependency")
_REQUIRES_PWRITE = pytest.mark.skipif(
    not hasattr(os, "pwrite"),
    reason="direct SEG-Y export requires POSIX os.pwrite",
)
_3D_FIELDS = [
    HeaderField(name="inline", byte=189, format=ScalarType.INT32),
    HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
]


@pytest.fixture(autouse=True)
def _export_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Save SEG-Y file headers on ingest and use deterministic multi-worker export defaults."""
    monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
    monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "2")


def _make_spec(fields: Sequence[HeaderField], *, include_coords: bool = True) -> SegySpec:
    full_fields = list(fields)
    if include_coords:
        existing = {f.name for f in fields}
        for name, byte, fmt in (
            ("coordinate_scalar", 71, ScalarType.INT16),
            ("cdp_x", 181, ScalarType.INT32),
            ("cdp_y", 185, ScalarType.INT32),
        ):
            if name not in existing:
                full_fields.append(HeaderField(name=name, byte=byte, format=fmt))
    spec = get_segy_standard(1).customize(trace_header_fields=full_fields)
    spec.segy_standard = SegyStandard.REV1
    spec.trace.data.format = ScalarType.FLOAT32
    return spec


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _make_3d_headers(
    inlines: Sequence[int],
    crosslines: Sequence[int],
    *,
    drop_pred: Callable[[int, int], bool] | None = None,
) -> dict[str, Sequence[int | float]]:
    coords = [(il, xl) for il in inlines for xl in crosslines if drop_pred is None or not drop_pred(il, xl)]
    return {
        "inline": [il for il, _ in coords],
        "crossline": [xl for _, xl in coords],
        "cdp_x": [il * 100 for il, _ in coords],
        "cdp_y": [xl * 50 for _, xl in coords],
    }


def _build_mdio(  # noqa: PLR0913
    tmp_path: Path,
    tag: str,
    segy_spec: SegySpec,
    *,
    header_columns: dict[str, Sequence[int | float]],
    n_samples: int,
    template_name: str,
    chunk_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    client: Literal["obstore"] | None = None,
    seed: int = 7,
    samples: np.ndarray | None = None,
    zero_leading_traces: bool = False,
) -> tuple[Path, Path]:
    n_traces = len(next(iter(header_columns.values())))
    factory = SegyFactory(spec=segy_spec, sample_interval=2000, samples_per_trace=n_samples)
    headers = factory.create_trace_header_template(n_traces)
    headers["coordinate_scalar"] = -100
    for name, values in header_columns.items():
        headers[name] = values
    if samples is None:
        samples = np.random.default_rng(seed).standard_normal((n_traces, n_samples)).astype(np.float32)
        if zero_leading_traces and n_traces >= 12:
            samples[:4] = 0.0

    src_sgy = tmp_path / f"{tag}.sgy"
    with src_sgy.open("wb") as fp:
        fp.write(factory.create_textual_header())
        fp.write(factory.create_binary_header())
        fp.write(factory.create_traces(headers, samples))

    tmpl = TemplateRegistry().get(template_name)
    tmpl.full_chunk_shape = chunk_shape
    tmpl.full_shard_shape = shard_shape
    mdio_dir = tmp_path / f"{tag}.mdio"
    segy_to_mdio(
        segy_spec=segy_spec,
        mdio_template=tmpl,
        input_path=src_sgy,
        output_path=mdio_dir,
        overwrite=True,
        client=client,
    )
    return src_sgy, mdio_dir


def _assert_export_parity(
    segy_spec: SegySpec,
    mdio_path: Path,
    tmp_path: Path,
    *,
    tag: str,
    selection_mask: np.ndarray | None = None,
) -> tuple[Path, Path]:
    fast_sgy = tmp_path / f"{tag}_fast.sgy"
    dask_sgy = tmp_path / f"{tag}_dask.sgy"
    expected_bytes = try_stream_to_segy(segy_spec, UPath(mdio_path), fast_sgy, selection_mask)
    assert expected_bytes is not None
    mdio_to_segy(segy_spec, mdio_path, dask_sgy, selection_mask=selection_mask)
    assert expected_bytes == fast_sgy.stat().st_size == dask_sgy.stat().st_size
    assert _sha256(fast_sgy) == _sha256(dask_sgy)
    return fast_sgy, dask_sgy


def _assert_full_and_masked_parity(  # noqa: PLR0913
    segy_spec: SegySpec,
    src_sgy: Path,
    mdio_dir: Path,
    tmp_path: Path,
    tag: str,
    mask: np.ndarray,
) -> Path:
    fast_full, _ = _assert_export_parity(segy_spec, mdio_dir, tmp_path, tag=f"full_{tag}")
    assert _sha256(fast_full) == _sha256(src_sgy)
    _, dask_masked = _assert_export_parity(segy_spec, mdio_dir, tmp_path, tag=f"masked_{tag}", selection_mask=mask)
    return dask_masked


@_REQUIRES_OBSTORE
@pytest.mark.parametrize("shards", [(4, 4, 8), None], ids=["sharded", "chunked"])
def test_cloud_export_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shards: tuple[int, int, int] | None
) -> None:
    """Cloud windows may split storage columns, interleave rows, and span multipart boundaries."""
    spec = _make_spec(_3D_FIELDS)
    src, mdio_dir = _build_mdio(
        tmp_path,
        "cloud",
        spec,
        header_columns=_make_3d_headers(range(7), range(9), drop_pred=lambda il, xl: il == 3 and xl < 5),
        n_samples=11,
        template_name="PostStack3DTime",
        chunk_shape=(2, 2, 4),
        shard_shape=shards,
    )
    mask = np.zeros((7, 9), dtype=bool)
    mask[1:6, 1::2] = True
    masked = tmp_path / "mask.sgy"
    mdio_to_segy(spec, mdio_dir, masked, selection_mask=mask)

    obs = get_obstore()
    store = obs.store.MemoryStore()
    monkeypatch.delattr(os, "pwrite", raising=False)
    trace_bytes = 240 + 11 * 4
    full_plan = _cloud_export._CloudPlan(
        part_size=1024,
        upload_concurrency=4,
        workers=2,
        window_budget_bytes=18 * trace_bytes,
        max_window_traces=18,
        target_window_traces=9,
    )
    masked_plan = _cloud_export._CloudPlan(
        part_size=1024,
        upload_concurrency=2,
        workers=2,
        window_budget_bytes=3 * trace_bytes,
        max_window_traces=3,
        target_window_traces=2,
    )
    with (
        patch.object(_cloud_export, "_plan_cloud_resources", return_value=full_plan),
        patch.object(obs.store, "from_url", return_value=store) as from_url,
        patch("mdio.converters.mdio.staged_local_segy_path", side_effect=AssertionError),
        patch("mdio.converters.mdio._export_with_dask", side_effect=AssertionError),
        patch.object(_shard_reader, "_read_index", wraps=_shard_reader._read_index) as read_index,
    ):
        output = UPath("s3://bucket/survey#1/out.sgy", region="us-west-2")
        mdio_to_segy(spec, mdio_dir, output, client="obstore")
        from_url.assert_called_once_with("s3://bucket/survey%231", region="us-west-2")
        assert bytes(obs.get(store, "out.sgy").bytes()) == src.read_bytes()
        if shards is not None:
            # 2x3 spatial shards x 2 time shards = 12 shard objects; cached across split windows.
            assert read_index.call_count <= 12

    monkeypatch.setattr(_cloud_export, "_MIN_PART_BYTES", 1)  # Force a mask count before upload.
    with (
        patch.object(_cloud_export, "_plan_cloud_resources", return_value=masked_plan),
        patch.object(obs.store, "from_url", return_value=store),
        patch("mdio.converters.mdio.staged_local_segy_path", side_effect=AssertionError),
        patch("mdio.converters.mdio._export_with_dask", side_effect=AssertionError),
    ):
        mdio_to_segy(spec, mdio_dir, "gs://bucket/masked.sgy", selection_mask=mask, client="obstore")
        assert bytes(obs.get(store, "masked.sgy").bytes()) == masked.read_bytes()


@_REQUIRES_OBSTORE
@_REQUIRES_PWRITE
class TestStreamingExportParity:
    """Bit-exact parity between streaming ``obstore`` export and reference Dask export."""

    def test_header_failure_after_shard_commit_blocks_export(self, tmp_path: Path) -> None:
        """A live mask and committed samples must not make an unfinished store exportable."""
        spec = _make_spec(_3D_FIELDS)
        with (
            patch("mdio.segy._workers._HeaderBuffers.flush", side_effect=OSError("header write failed")),
            pytest.raises(OSError, match="header write failed"),
        ):
            _build_mdio(
                tmp_path,
                "incomplete",
                spec,
                header_columns=_make_3d_headers([1, 2], [10, 11]),
                n_samples=8,
                template_name="PostStack3DTime",
                chunk_shape=(1, 1, 4),
                shard_shape=(2, 2, 8),
                client="obstore",
                samples=np.ones((4, 8), dtype=np.float32),
            )
        mdio_dir = tmp_path / "incomplete.mdio"
        group = zarr.open_group(mdio_dir, mode="r")
        np.testing.assert_array_equal(group.get_array("trace_mask")[:], True)
        np.testing.assert_array_equal(group.get_array("amplitude")[:], 1)

        output = tmp_path / "existing.sgy"
        output.write_bytes(b"original")
        clients: tuple[Literal["obstore"] | None, ...] = (None, "obstore")
        for client in clients:
            with pytest.raises(RuntimeError, match="SEG-Y ingestion is incomplete"):
                mdio_to_segy(spec, mdio_dir, output, client=client)
            assert output.read_bytes() == b"original"

    def test_3d_full_and_masked_parity_with_edges_gaps_and_empty_shards(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full and unaligned masked 3D exports match Dask byte-for-byte."""
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "4")
        spec = _make_spec(_3D_FIELDS)
        # Shape (11, 10, 15) with chunks=(4, 4, 6), shards=(8, 8, 12):
        # exercises full shards, edge shards, dead traces, zero-amplitude traces, and an empty quadrant.
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "3d",
            spec,
            header_columns=_make_3d_headers(
                range(10, 21),
                range(100, 120, 2),
                drop_pred=lambda il, xl: (il >= 18 and xl >= 116) or (il == 13 and xl == 104),
            ),
            n_samples=15,
            template_name="PostStack3DTime",
            chunk_shape=(4, 4, 6),
            shard_shape=(8, 8, 12),
            client="obstore",
            zero_leading_traces=True,
        )
        mask = np.zeros((11, 10), dtype=bool)
        mask[2:10, 3:9] = True
        mask[5, 5] = False
        dask_masked = _assert_full_and_masked_parity(spec, src_sgy, mdio_dir, tmp_path, "3d", mask)

        # Exercise public mdio_to_segy(..., client="obstore") dispatch directly.
        via_obstore = tmp_path / "public_obstore.sgy"
        mdio_to_segy(spec, mdio_dir, via_obstore, selection_mask=mask, client="obstore")
        assert _sha256(via_obstore) == _sha256(dask_masked)

    @pytest.mark.parametrize("shard_shape", [(8, 12), None], ids=["sharded", "chunked"])
    def test_2d_full_and_masked_parity(
        self, tmp_path: Path, shard_shape: tuple[int, int] | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2D full and masked exports match Dask, including rows split across writes."""
        spec = _make_spec([HeaderField(name="cdp", byte=21, format=ScalarType.INT32)])
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "2d",
            spec,
            header_columns={"cdp": [c for c in range(1, 20) if c not in (7, 8, 15)]},
            n_samples=14,
            template_name="PostStack2DTime",
            chunk_shape=(4, 6),
            shard_shape=shard_shape,
            seed=11,
        )
        mask = np.zeros(zarr.open_array(mdio_dir / "trace_mask", mode="r").shape, dtype=bool)
        mask[3:12] = True
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "1")
        batch_bytes = 2 * spec.trace.itemsize
        with (
            patch("mdio.segy._shard_exporter._SERIALIZATION_BATCH_BYTES", batch_bytes),
            patch("os.pwrite", wraps=os.pwrite) as write,
        ):
            _assert_full_and_masked_parity(spec, src_sgy, mdio_dir, tmp_path, "2d", mask)
        assert max(len(call.args[1]) for call in write.call_args_list) == batch_bytes

    def test_4d_gather_parity(self, tmp_path: Path) -> None:
        """4D sharded gather export matches Dask byte-for-byte."""
        spec = _make_spec([*_3D_FIELDS, HeaderField(name="offset", byte=37, format=ScalarType.INT32)])
        coords = [
            (il, xl, off)
            for il in range(1, 6)
            for xl in range(10, 15)
            for off in (25, 50, 75, 100, 125)
            if not (il == 3 and off == 75)
        ]
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "4d",
            spec,
            header_columns={
                "inline": [il for il, _, _ in coords],
                "crossline": [xl for _, xl, _ in coords],
                "offset": [off for _, _, off in coords],
            },
            n_samples=10,
            template_name="CdpOffsetGathers3DTime",
            chunk_shape=(2, 2, 2, 4),
            shard_shape=(4, 4, 4, 8),
            seed=19,
        )
        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[1:5, 0:4, 1:4] = True
        _assert_full_and_masked_parity(spec, src_sgy, mdio_dir, tmp_path, "4d", mask)

    def test_5d_coca_gather_parity(self, tmp_path: Path) -> None:
        """5D canonical CoCA gather export (with leading unit shard) matches Dask byte-for-byte."""
        spec = _make_spec(
            [
                *_3D_FIELDS,
                HeaderField(name="offset", byte=37, format=ScalarType.INT32),
                HeaderField(name="azimuth", byte=233, format=ScalarType.FLOAT32),
            ]
        )
        coords = [
            (il, xl, off, az)
            for il in (1, 2, 3)
            for xl in (10, 11, 12)
            for off in (100, 200, 300)
            for az in (0.0, 45.0, 90.0)
            if not (il == 2 and off == 200)
        ]
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "5d",
            spec,
            header_columns={
                "inline": [il for il, _, _, _ in coords],
                "crossline": [xl for _, xl, _, _ in coords],
                "offset": [off for _, _, off, _ in coords],
                "azimuth": [az for _, _, _, az in coords],
                "cdp_x": [il * 100 for il, _, _, _ in coords],
                "cdp_y": [xl * 50 for _, xl, _, _ in coords],
            },
            n_samples=8,
            template_name="CocaGathers3DTime",
            chunk_shape=(1, 2, 2, 2, 4),
            shard_shape=(1, 2, 2, 2, 8),
            client="obstore",
            seed=41,
        )
        mask = np.zeros((3, 3, 3, 3), dtype=bool)
        mask[0:3, 1:3, 0:2, 1:3] = True
        _assert_full_and_masked_parity(spec, src_sgy, mdio_dir, tmp_path, "5d", mask)

    def test_ibm32_header_projection_parity(self, tmp_path: Path) -> None:
        """IBM32 trace header fields round-trip identically through sharded export."""
        spec = _make_spec([*_3D_FIELDS, HeaderField(name="custom_ibm", byte=233, format=ScalarType.IBM32)])
        hdrs = _make_3d_headers(range(1, 7), range(1, 7))
        hdrs["custom_ibm"] = [
            float(il) * 1.25 - float(xl) * 0.5 for il, xl in zip(hdrs["inline"], hdrs["crossline"], strict=True)
        ]
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "ibm32",
            spec,
            header_columns=hdrs,
            n_samples=8,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 4),
            shard_shape=(4, 4, 8),
            seed=23,
        )
        fast_full, _ = _assert_export_parity(spec, mdio_dir, tmp_path, tag="ibm32")
        assert _sha256(fast_full) == _sha256(src_sgy)

    def test_elided_inner_chunk_and_absent_time_shard_parity(self, tmp_path: Path) -> None:
        """Elided all-fill inner chunks and absent time shards match Dask byte-for-byte."""
        spec = _make_spec(_3D_FIELDS)
        # Shape (8, 8, 16) with chunks=(4, 4, 4), shards=(8, 8, 8) -> 2 time shards: [0:8] and [8:16].
        samples_grid = np.random.default_rng(31).standard_normal((8, 8, 16)).astype(np.float32)
        samples_grid[:4, :4, 4:8] = np.nan  # elided inner chunk inside time shard 0
        samples_grid[:, :, 8:16] = np.nan  # entire time shard 1 omitted on disk (triggers NotFoundError)
        expected_count = np.count_nonzero(np.isfinite(samples_grid))

        _, mdio_dir = _build_mdio(
            tmp_path,
            "elided",
            spec,
            header_columns=_make_3d_headers(range(1, 9), range(10, 18)),
            n_samples=16,
            template_name="PostStack3DTime",
            chunk_shape=(4, 4, 4),
            shard_shape=(8, 8, 8),
            client="obstore",
            samples=samples_grid.reshape(-1, 16),
        )
        group = zarr.open_group(mdio_dir, mode="r")
        attrs = group.attrs["attributes"]
        assert isinstance(attrs, dict)
        var_name = attrs["defaultVariableName"]
        assert isinstance(var_name, str)
        stats_json = group[var_name].attrs["statsV1"]
        assert isinstance(stats_json, str)
        stats = SummaryStatistics.model_validate_json(stats_json)
        assert stats.count == expected_count
        assert (mdio_dir / var_name / "c" / "0" / "0" / "0").exists()
        assert not (mdio_dir / var_name / "c" / "0" / "0" / "1").exists()
        _assert_export_parity(spec, mdio_dir, tmp_path, tag="elided")

    def test_reordered_and_subset_header_projection_parity(self, tmp_path: Path) -> None:
        """Reordered and subset SegySpecs project headers identically to Dask under client='obstore'."""
        spec = _make_spec(_3D_FIELDS)
        _, mdio_dir = _build_mdio(
            tmp_path,
            "proj",
            spec,
            header_columns=_make_3d_headers([1, 2, 3, 4], [10, 11, 12, 13]),
            n_samples=8,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 4),
            shard_shape=(4, 4, 8),
            client="obstore",
        )
        reordered_spec = _make_spec(list(reversed(_3D_FIELDS)))
        _assert_export_parity(reordered_spec, mdio_dir, tmp_path, tag="reordered_hdr")

        subset_spec = _make_spec(
            [_3D_FIELDS[0], HeaderField(name="cdp_x", byte=181, format=ScalarType.INT32)],
            include_coords=False,
        )
        _assert_export_parity(subset_spec, mdio_dir, tmp_path, tag="subset_hdr")

    def test_exported_file_respects_umask_and_sparse_header_reads(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Staged export honors process umask (not 0600) and matches Dask on sparse masks."""
        spec = _make_spec(_3D_FIELDS)
        _, mdio_dir = _build_mdio(
            tmp_path,
            "sparse",
            spec,
            header_columns=_make_3d_headers(range(1, 9), range(10, 18)),
            n_samples=8,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 4),
            shard_shape=(8, 8, 8),
        )
        # Diagonal corners inside one 8x8 shard (4x4=16 inner blocks, only 2 live -> <50% bbox fill).
        sparse_mask = np.zeros((8, 8), dtype=bool)
        sparse_mask[0, 0] = sparse_mask[7, 7] = True

        ref_file = tmp_path / "umask_ref.bin"
        ref_file.write_bytes(b"")
        expected_mode = ref_file.stat().st_mode & 0o777

        dask_out, fast_out = tmp_path / "sparse_dask.sgy", tmp_path / "sparse_fast.sgy"
        mdio_to_segy(spec, mdio_dir, dask_out, selection_mask=sparse_mask)
        with caplog.at_level(logging.WARNING, logger="mdio.segy"):
            mdio_to_segy(spec, mdio_dir, fast_out, selection_mask=sparse_mask, client="obstore")

        assert "falling back" not in caplog.text
        assert fast_out.read_bytes() == dask_out.read_bytes()
        assert (fast_out.stat().st_mode & 0o777) == expected_mode

    def test_daemon_in_process_fallback_parity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Daemonic processes (e.g. Dask/Celery workers) export bit-exactly sequentially in-process."""
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "4")
        spec = _make_spec(_3D_FIELDS)
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "daemon",
            spec,
            header_columns=_make_3d_headers(range(1, 9), range(1, 9)),
            n_samples=12,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 4),
            shard_shape=(4, 4, 8),
            client="obstore",
        )
        daemon_out = tmp_path / "daemon_out.sgy"
        with patch(
            "mdio.segy._pool.mp.current_process",
            return_value=SimpleNamespace(daemon=True, pid=os.getpid()),
        ):
            assert try_stream_to_segy(spec, UPath(mdio_dir), daemon_out) == src_sgy.stat().st_size
        assert _sha256(daemon_out) == _sha256(src_sgy)

    def test_unsharded_128_cube_full_and_masked_parity(self, tmp_path: Path) -> None:
        """Purely chunked 128-cube Zarr v3 store streams directly with full and masked parity."""
        spec = _make_spec(_3D_FIELDS)
        # Shape (4, 4, 136) with default 128^3 chunks: 2 time chunks ([0:128] full, [128:136] edge).
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "unsharded_128",
            spec,
            header_columns=_make_3d_headers(
                [1, 2, 3, 4],
                [10, 11, 12, 13],
                drop_pred=lambda il, xl: il == 2 and xl == 11,
            ),
            n_samples=136,
            template_name="PostStack3DTime",
            chunk_shape=(128, 128, 128),
            shard_shape=None,
            seed=47,
        )
        data_array = zarr.open_array(mdio_dir / "amplitude", mode="r")
        assert data_array.chunks == (128, 128, 128)
        assert data_array.shards is None

        mask = np.zeros((4, 4), dtype=bool)
        mask[1:4, 0:3] = True
        mask[2, 2] = False
        expected = _assert_full_and_masked_parity(spec, src_sgy, mdio_dir, tmp_path, "u128", mask)

        output = tmp_path / "public_obstore.sgy"
        with (
            patch("mdio.converters.mdio._export_with_dask") as dask_export,
            patch("mdio.converters.mdio.concat_files") as concat,
            patch("os.pwrite", wraps=os.pwrite) as pwrite,
        ):
            mdio_to_segy(spec, mdio_dir, output, selection_mask=mask, client="obstore")
        dask_export.assert_not_called()
        concat.assert_not_called()
        pwrite.assert_called()
        assert _sha256(output) == _sha256(expected)

    def test_unsharded_multichunk_elided_and_sparse_parity(self, tmp_path: Path) -> None:
        """Unsharded multi-chunk edges, missing all-fill chunks, and sparse traces match Dask."""
        spec = _make_spec(_3D_FIELDS)
        headers = _make_3d_headers(
            range(1, 8), range(10, 16), drop_pred=lambda il, xl: (il <= 3 and xl >= 13) or (il == 5 and xl == 11)
        )
        samples = np.random.default_rng(53).standard_normal((len(headers["inline"]), 13)).astype(np.float32)
        samples[:9, 5:10] = np.nan  # First spatial block, middle time chunk.
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "unsharded_multi",
            spec,
            header_columns=headers,
            n_samples=13,
            template_name="PostStack3DTime",
            chunk_shape=(3, 3, 5),
            shard_shape=None,
            samples=samples,
        )
        first = mdio_dir / "amplitude" / "c" / "0" / "0"
        assert (first / "0").exists()
        assert not (first / "1").exists()
        assert (first / "2").exists()
        sparse_mask = np.zeros((7, 6), dtype=bool)
        sparse_mask[[0, 0, 4, 4, 6], [0, 4, 1, 4, 5]] = True
        _assert_full_and_masked_parity(spec, src_sgy, mdio_dir, tmp_path, "umulti", sparse_mask)


class TestShardedExportFallbacks:
    """End-to-end dispatch and fallback tests that run across POSIX and Windows."""

    @_REQUIRES_OBSTORE
    @_REQUIRES_PWRITE
    @pytest.mark.parametrize("shard_shape", [(2, 2, 8), None], ids=["sharded", "chunked"])
    def test_unsigned_samples_use_cf_decoding(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, shard_shape: tuple[int, int, int] | None
    ) -> None:
        """Signed storage of unsigned samples must export 65535, not -1."""
        spec = _make_spec(_3D_FIELDS)
        src, mdio_dir = _build_mdio(
            tmp_path,
            "unsigned",
            spec,
            header_columns=_make_3d_headers([1, 2], [10, 11]),
            n_samples=8,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 4),
            shard_shape=shard_shape,
            samples=np.full((4, 8), 65535, dtype=np.float32),
        )
        group = zarr.open_group(mdio_dir, mode="r+")
        group.create_array(
            "amplitude",
            data=np.full((2, 2, 8), -1, dtype=np.int16),
            chunks=(2, 2, 4),
            shards=shard_shape,
            dimension_names=("inline", "crossline", "time"),
            attributes={"_Unsigned": "true"},
            overwrite=True,
        )
        output = tmp_path / "decoded.sgy"
        mdio_to_segy(spec, mdio_dir, output, client="obstore")
        assert "CF mask/scale coding" in caplog.text
        assert output.read_bytes() == src.read_bytes()

    def test_non_default_client_computes_mask_and_blocks(self, tmp_path: Path) -> None:
        """Both graphs use the requested client; a local export ignores the ambient client too."""
        if distributed is None:
            pytest.skip("requires optional 'distributed' dependency")

        spec = _make_spec(_3D_FIELDS)
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "scheduler",
            spec,
            header_columns=_make_3d_headers([1, 2], [10, 11]),
            n_samples=8,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 8),
            shard_shape=None,
        )
        local, output = tmp_path / "local.sgy", tmp_path / "distributed.sgy"
        mask = np.ones((2, 2), dtype=bool)
        with (
            distributed.Client(  # type: ignore[no-untyped-call]
                processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None
            ) as ambient,
            distributed.Client(ambient.cluster, set_as_default=False) as client,  # type: ignore[no-untyped-call]
            patch.object(ambient, "get", wraps=ambient.get) as ambient_get,
            patch.object(client, "get", wraps=client.get) as client_get,
        ):
            mdio_to_segy(spec, mdio_dir, output, selection_mask=mask, client=client)
            assert client_get.call_count == 2  # Trace mask, then serialized blocks.
            mdio_to_segy(spec, mdio_dir, local)
            ambient_get.assert_not_called()
        assert output.read_bytes() == local.read_bytes() == src_sgy.read_bytes()

    @pytest.mark.parametrize("visible_bytes", [0, 3600], ids=["empty", "headers-only"])
    def test_distributed_incomplete_merge_preserves_destination(self, tmp_path: Path, visible_bytes: int) -> None:
        """A successful worker result cannot publish an incomplete file visible to the driver."""
        if distributed is None:
            pytest.skip("requires optional 'distributed' dependency")

        spec = _make_spec(_3D_FIELDS)
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "distributed",
            spec,
            header_columns=_make_3d_headers([1, 2], [10, 11]),
            n_samples=8,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 8),
            shard_shape=None,
        )
        output = tmp_path / "existing.sgy"
        output.write_bytes(b"original")
        before = set(tmp_path.iterdir())

        def incomplete_merge(paths: list[Path]) -> Path:
            with paths[0].open("r+b") as staged:
                staged.truncate(visible_bytes)
            return paths[0]

        with (
            distributed.Client(  # type: ignore[no-untyped-call]
                processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None
            ) as client,
            patch("mdio.converters.mdio.concat_files", incomplete_merge),
            pytest.raises(RuntimeError, match=rf"expected {src_sgy.stat().st_size}, got {visible_bytes}\..*share"),
        ):
            mdio_to_segy(spec, mdio_dir, output, client=client)
        assert output.read_bytes() == b"original"
        assert set(tmp_path.iterdir()) == before

    def test_client_dispatch_defaults_to_fsspec(self, tmp_path: Path) -> None:
        """Default ``client=None`` stays on fsspec/Zarr without invoking obstore ingest or export."""
        spec = _make_spec(_3D_FIELDS)
        with patch("mdio.segy._shard_layout.ShardCodecSpec.from_array") as mock_layout:
            src_sgy, mdio_dir = _build_mdio(
                tmp_path,
                "dispatch",
                spec,
                header_columns=_make_3d_headers([1, 2, 3, 4], [10, 11, 12, 13]),
                n_samples=8,
                template_name="PostStack3DTime",
                chunk_shape=(2, 2, 4),
                shard_shape=(4, 4, 8),
            )
            mock_layout.assert_not_called()

        fsspec_out = tmp_path / "fsspec_out.sgy"
        with patch("mdio.converters.mdio.try_stream_to_segy") as mock_fast:
            mdio_to_segy(spec, mdio_dir, fsspec_out)
            mock_fast.assert_not_called()
        assert _sha256(fsspec_out) == _sha256(src_sgy)

    @_REQUIRES_OBSTORE
    def test_unsharded_ingest_warns_and_export_streams_directly(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Unsharded MDIO warns on obstore ingest; export streams on POSIX and falls back without os.pwrite."""
        spec = _make_spec(_3D_FIELDS)
        with caplog.at_level(logging.WARNING, logger="mdio.segy._obstore"):
            src_sgy, mdio_dir = _build_mdio(
                tmp_path,
                "unsharded",
                spec,
                header_columns=_make_3d_headers([1, 2, 3, 4], [10, 11, 12, 13]),
                n_samples=8,
                template_name="PostStack3DTime",
                chunk_shape=(4, 4, 8),
                shard_shape=None,
                client="obstore",
            )
        assert "unsharded" in caplog.text

        caplog.clear()
        out_sgy = tmp_path / "out.sgy"
        with caplog.at_level(logging.WARNING, logger="mdio.segy"):
            mdio_to_segy(spec, mdio_dir, out_sgy, client="obstore")
        if hasattr(os, "pwrite"):
            assert "falling back" not in caplog.text
        else:
            assert "os.pwrite" in caplog.text
        assert _sha256(out_sgy) == _sha256(src_sgy)

    @_REQUIRES_OBSTORE
    def test_no_pwrite_routes_obstore_export_to_dask_fallback(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without os.pwrite (e.g. Windows), client='obstore' warns and falls back to Dask."""
        spec = _make_spec(_3D_FIELDS)
        src_sgy, mdio_dir = _build_mdio(
            tmp_path,
            "win_fallback",
            spec,
            header_columns=_make_3d_headers([1, 2, 3, 4], [10, 11, 12, 13]),
            n_samples=8,
            template_name="PostStack3DTime",
            chunk_shape=(2, 2, 4),
            shard_shape=(4, 4, 8),
            client="obstore",
        )
        out_sgy = tmp_path / "fallback.sgy"
        monkeypatch.delattr(os, "pwrite", raising=False)
        mdio_to_segy(spec, mdio_dir, out_sgy, client="obstore")
        assert "os.pwrite" in caplog.text
        assert _sha256(out_sgy) == _sha256(src_sgy)
