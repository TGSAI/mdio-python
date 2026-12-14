"""Unit and parity tests for ``obstore``-backed streaming sharded SEG-Y export."""

from __future__ import annotations

import hashlib
import logging
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
import zarr
from segy.factory import SegyFactory
from segy.schema import HeaderField
from segy.schema import ScalarType
from segy.standards import get_segy_standard
from upath import UPath

from mdio import mdio_to_segy
from mdio import segy_to_mdio
from mdio.builder.template_registry import TemplateRegistry
from mdio.exceptions import MDIOMissingVariableError
from mdio.segy import _shard_exporter
from mdio.segy import _shard_writer
from mdio.segy._shard_exporter import _plan_export
from mdio.segy._shard_exporter import _plan_live_mask_and_tasks
from mdio.segy._shard_exporter import try_export_sharded_to_segy
from mdio.segy._shard_writer import ShardLayout

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from segy.schema import SegySpec

    from mdio.builder.templates.base import AbstractDatasetTemplate


def _make_spec(fields: list[HeaderField]) -> SegySpec:
    existing = {f.name for f in fields}
    full_fields = list(fields)
    for name, byte, fmt in (
        ("coordinate_scalar", 71, ScalarType.INT16),
        ("cdp_x", 181, ScalarType.INT32),
        ("cdp_y", 185, ScalarType.INT32),
    ):
        if name not in existing:
            full_fields.append(HeaderField(name=name, byte=byte, format=fmt))
    spec = get_segy_standard(1).customize(trace_header_fields=full_fields)
    spec.segy_standard = 1
    spec.trace.data.format = ScalarType.FLOAT32
    return spec


def _make_template(
    name: str,
    chunk_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None = None,
) -> AbstractDatasetTemplate:
    tmpl = TemplateRegistry().get(name)
    tmpl.full_chunk_shape = chunk_shape
    tmpl.full_shard_shape = shard_shape
    return tmpl


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_synthetic_3d_segy(  # noqa: PLR0913
    path: Path,
    segy_spec: SegySpec,
    *,
    inlines: list[int],
    crosslines: list[int],
    n_samples: int,
    drop_pred: Callable[[int, int], bool] | None = None,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    factory = SegyFactory(spec=segy_spec, sample_interval=2000, samples_per_trace=n_samples)
    coords = [(il, xl) for il in inlines for xl in crosslines if drop_pred is None or not drop_pred(il, xl)]
    n_traces = len(coords)
    headers = factory.create_trace_header_template(n_traces)
    headers["coordinate_scalar"] = -100
    for idx, (il, xl) in enumerate(coords):
        headers["inline"][idx] = il
        headers["crossline"][idx] = xl
        headers["cdp_x"][idx] = il * 100
        headers["cdp_y"][idx] = xl * 50
    samples = rng.standard_normal((n_traces, n_samples)).astype(np.float32)
    # Include all-zero traces to verify exact preservation of zero-amplitude traces.
    if n_traces >= 12:
        samples[:4] = 0.0

    text_hdr = factory.create_textual_header()
    bin_hdr = factory.create_binary_header()
    trace_bytes = factory.create_traces(headers, samples)
    with path.open("wb") as fp:
        fp.write(text_hdr)
        fp.write(bin_hdr)
        fp.write(trace_bytes)
    return path


def _ingest_small_3d_sharded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tag: str,
) -> tuple[SegySpec, Path]:
    monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
    spec = _make_spec(
        [
            HeaderField(name="inline", byte=189, format=ScalarType.INT32),
            HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
        ]
    )
    src_sgy = _write_synthetic_3d_segy(
        tmp_path / f"{tag}.sgy",
        spec,
        inlines=[1, 2, 3, 4],
        crosslines=[10, 11, 12, 13],
        n_samples=8,
    )
    mdio_dir = tmp_path / f"{tag}.mdio"
    segy_to_mdio(
        segy_spec=spec,
        mdio_template=_make_template("PostStack3DTime", (2, 2, 4), (4, 4, 8)),
        input_path=src_sgy,
        output_path=mdio_dir,
        overwrite=True,
        client="obstore",
    )
    return spec, mdio_dir


def _export_both_and_assert_identical(
    segy_spec: SegySpec,
    mdio_path: Path,
    tmp_path: Path,
    *,
    tag: str,
    selection_mask: np.ndarray | None = None,
) -> tuple[Path, Path]:
    fast_sgy = tmp_path / f"{tag}_fast.sgy"
    dask_sgy = tmp_path / f"{tag}_dask.sgy"

    # 1. Streaming obstore + pwrite path (explicit client="obstore").
    used_fast = try_export_sharded_to_segy(
        segy_spec=segy_spec,
        input_path=UPath(mdio_path),
        output_path=UPath(fast_sgy),
        selection_mask=selection_mask,
    )
    assert used_fast is True

    # 2. Reference fsspec/Dask path (default client=None).
    mdio_to_segy(
        segy_spec=segy_spec,
        input_path=mdio_path,
        output_path=dask_sgy,
        selection_mask=selection_mask,
    )

    assert fast_sgy.stat().st_size == dask_sgy.stat().st_size
    assert _sha256(fast_sgy) == _sha256(dask_sgy)
    return fast_sgy, dask_sgy


class TestShardedExportParity:
    """Bit-exact parity between streaming ``obstore`` export and reference Dask export."""

    def test_3d_full_and_masked_parity_with_edges_gaps_and_empty_shards(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full and unaligned masked 3D exports match Dask byte-for-byte."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "4")

        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
                HeaderField(name="cdp_x", byte=181, format=ScalarType.INT32),
                HeaderField(name="cdp_y", byte=185, format=ScalarType.INT32),
            ]
        )
        # Shape (11, 10, 15) with chunks=(4, 4, 6), shards=(8, 8, 12):
        # exercises full shards, edge shards, dead traces, and an empty spatial shard quadrant.
        src_sgy = _write_synthetic_3d_segy(
            tmp_path / "src_3d.sgy",
            spec,
            inlines=list(range(10, 21)),
            crosslines=list(range(100, 120, 2)),
            n_samples=15,
            drop_pred=lambda il, xl: (il >= 18 and xl >= 116) or (il == 13 and xl == 104),
        )
        mdio_dir = tmp_path / "vol_3d.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("PostStack3DTime", (4, 4, 6), (8, 8, 12)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
            client="obstore",
        )

        # Full export via mdio_to_segy must match both Dask export AND original SEG-Y traces.
        fast_full, _ = _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="full_3d")
        assert _sha256(fast_full) == _sha256(src_sgy)

        # Unaligned subset mask spanning multiple inner chunks & shard boundaries.
        mask = np.zeros((11, 10), dtype=bool)
        mask[2:10, 3:9] = True
        mask[5, 5] = False
        _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="masked_3d", selection_mask=mask)

        # Exercise public mdio_to_segy(..., client="obstore") dispatch directly.
        via_obstore = tmp_path / "public_obstore.sgy"
        mdio_to_segy(
            segy_spec=spec,
            input_path=mdio_dir,
            output_path=via_obstore,
            selection_mask=mask,
            client="obstore",
        )
        assert _sha256(via_obstore) == _sha256(tmp_path / "masked_3d_dask.sgy")

    def test_2d_full_and_masked_parity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """2D sharded volume full and masked exports match Dask byte-for-byte."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "2")

        spec = _make_spec([HeaderField(name="cdp", byte=21, format=ScalarType.INT32)])
        factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=14)
        cdps = [c for c in range(1, 20) if c not in (7, 8, 15)]
        headers = factory.create_trace_header_template(len(cdps))
        headers["coordinate_scalar"] = -100
        headers["cdp"] = cdps
        samples = np.random.default_rng(11).standard_normal((len(cdps), 14)).astype(np.float32)

        src_sgy = tmp_path / "src_2d.sgy"
        with src_sgy.open("wb") as fp:
            fp.write(factory.create_textual_header())
            fp.write(factory.create_binary_header())
            fp.write(factory.create_traces(headers, samples))

        mdio_dir = tmp_path / "vol_2d.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("PostStack2DTime", (4, 6), (8, 12)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
        )

        fast_full, _ = _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="full_2d")
        assert _sha256(fast_full) == _sha256(src_sgy)

        trace_mask_shape = zarr.open_group(mdio_dir.as_posix(), mode="r")["trace_mask"].shape
        mask = np.zeros(trace_mask_shape, dtype=bool)
        mask[3:12] = True
        _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="masked_2d", selection_mask=mask)

    def test_4d_gather_parity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """4D sharded gather export matches Dask byte-for-byte."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "2")

        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
                HeaderField(name="offset", byte=37, format=ScalarType.INT32),
            ]
        )
        factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=10)
        coords = [
            (il, xl, off)
            for il in range(1, 6)
            for xl in range(10, 15)
            for off in (25, 50, 75, 100, 125)
            if not (il == 3 and off == 75)
        ]
        headers = factory.create_trace_header_template(len(coords))
        headers["coordinate_scalar"] = -100
        for i, (il, xl, off) in enumerate(coords):
            headers["inline"][i] = il
            headers["crossline"][i] = xl
            headers["offset"][i] = off
        samples = np.random.default_rng(19).standard_normal((len(coords), 10)).astype(np.float32)

        src_sgy = tmp_path / "src_4d.sgy"
        with src_sgy.open("wb") as fp:
            fp.write(factory.create_textual_header())
            fp.write(factory.create_binary_header())
            fp.write(factory.create_traces(headers, samples))

        mdio_dir = tmp_path / "vol_4d.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("CdpOffsetGathers3DTime", (2, 2, 2, 4), (4, 4, 4, 8)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
        )

        fast_full, _ = _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="full_4d")
        assert _sha256(fast_full) == _sha256(src_sgy)

        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[1:5, 0:4, 1:4] = True
        _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="masked_4d", selection_mask=mask)

    def test_ibm32_header_projection_parity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """IBM32 trace header fields round-trip identically through sharded export."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "2")

        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
                HeaderField(name="custom_ibm", byte=233, format=ScalarType.IBM32),
            ]
        )
        factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=8)
        coords = [(il, xl) for il in range(1, 7) for xl in range(1, 7)]
        headers = factory.create_trace_header_template(len(coords))
        headers["coordinate_scalar"] = -100
        for idx, (il, xl) in enumerate(coords):
            headers["inline"][idx] = il
            headers["crossline"][idx] = xl
            headers["custom_ibm"][idx] = float(il) * 1.25 - float(xl) * 0.5
        samples = np.random.default_rng(23).standard_normal((len(coords), 8)).astype(np.float32)

        src_sgy = tmp_path / "src_ibm32.sgy"
        with src_sgy.open("wb") as fp:
            fp.write(factory.create_textual_header())
            fp.write(factory.create_binary_header())
            fp.write(factory.create_traces(headers, samples))

        mdio_dir = tmp_path / "vol_ibm32.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("PostStack3DTime", (2, 2, 4), (4, 4, 8)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
        )

        fast_full, _ = _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="ibm32")
        assert _sha256(fast_full) == _sha256(src_sgy)

    def test_elided_inner_chunk_and_absent_time_shard_parity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Elided all-fill inner chunks and absent time shards match Dask byte-for-byte."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "2")

        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            ]
        )
        # Shape (8, 8, 16) with chunks=(4, 4, 4), shards=(8, 8, 8) -> 2 time shards: [0:8] and [8:16].
        factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=16)
        coords = [(il, xl) for il in range(1, 9) for xl in range(10, 18)]
        headers = factory.create_trace_header_template(len(coords))
        headers["coordinate_scalar"] = -100
        for idx, (il, xl) in enumerate(coords):
            headers["inline"][idx] = il
            headers["crossline"][idx] = xl
        samples = np.random.default_rng(31).standard_normal((len(coords), 16)).astype(np.float32)
        # 1) Make inner chunk (0:4, 0:4, 4:8) strictly fill_value (NaN) -> elided inside time shard 0.
        # 2) Make entire time shard 1 (:, :, 8:16) strictly fill_value (NaN) -> shard file omitted on disk.
        samples_grid = samples.reshape(8, 8, 16)
        samples_grid[:4, :4, 4:8] = np.nan
        samples_grid[:, :, 8:16] = np.nan

        src_sgy = tmp_path / "src_elided.sgy"
        with src_sgy.open("wb") as fp:
            fp.write(factory.create_textual_header())
            fp.write(factory.create_binary_header())
            fp.write(factory.create_traces(headers, samples_grid.reshape(-1, 16)))

        mdio_dir = tmp_path / "vol_elided.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("PostStack3DTime", (4, 4, 4), (8, 8, 8)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
            client="obstore",
        )

        # Confirm time shard 0 exists on disk and time shard 1 was truly elided (triggers NotFoundError).
        grp = zarr.open_group(mdio_dir, mode="r")
        var_name = grp.attrs["attributes"]["defaultVariableName"]
        data_root = mdio_dir / var_name / "c"
        assert (data_root / "0" / "0" / "0").exists()
        assert not (data_root / "0" / "0" / "1").exists()

        _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="elided")

    def test_5d_coca_gather_parity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """5D canonical CoCA gather export (with leading unit shard) matches Dask byte-for-byte."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "2")

        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
                HeaderField(name="offset", byte=37, format=ScalarType.INT32),
                HeaderField(name="azimuth", byte=233, format=ScalarType.FLOAT32),
            ]
        )
        factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=8)
        coords = [
            (il, xl, off, az)
            for il in (1, 2, 3)
            for xl in (10, 11, 12)
            for off in (100, 200, 300)
            for az in (0.0, 45.0, 90.0)
            if not (il == 2 and off == 200)
        ]
        headers = factory.create_trace_header_template(len(coords))
        headers["coordinate_scalar"] = -100
        for idx, (il, xl, off, az) in enumerate(coords):
            headers["inline"][idx] = il
            headers["crossline"][idx] = xl
            headers["offset"][idx] = off
            headers["azimuth"][idx] = az
            headers["cdp_x"][idx] = il * 100
            headers["cdp_y"][idx] = xl * 50
        samples = np.random.default_rng(41).standard_normal((len(coords), 8)).astype(np.float32)

        src_sgy = tmp_path / "src_5d.sgy"
        with src_sgy.open("wb") as fp:
            fp.write(factory.create_textual_header())
            fp.write(factory.create_binary_header())
            fp.write(factory.create_traces(headers, samples))

        mdio_dir = tmp_path / "vol_5d.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("CocaGathers3DTime", (1, 2, 2, 2, 4), (1, 2, 2, 2, 8)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
            client="obstore",
        )

        fast_full, _ = _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="full_5d")
        assert _sha256(fast_full) == _sha256(src_sgy)

        mask = np.zeros((3, 3, 3, 3), dtype=bool)
        mask[0:3, 1:3, 0:2, 1:3] = True
        _export_both_and_assert_identical(spec, mdio_dir, tmp_path, tag="masked_5d", selection_mask=mask)

    def test_reordered_and_subset_header_projection_parity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reordered and subset SegySpecs project headers identically to Dask under client='obstore'."""
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "2")
        _, mdio_dir = _ingest_small_3d_sharded(tmp_path, monkeypatch, tag="proj")

        reordered_spec = _make_spec(
            [
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
            ]
        )
        _export_both_and_assert_identical(reordered_spec, mdio_dir, tmp_path, tag="reordered_hdr")

        subset_spec = get_segy_standard(1).customize(
            trace_header_fields=[
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="cdp_x", byte=181, format=ScalarType.INT32),
            ]
        )
        subset_spec.segy_standard = 1
        subset_spec.trace.data.format = ScalarType.FLOAT32
        _export_both_and_assert_identical(subset_spec, mdio_dir, tmp_path, tag="subset_hdr")


class TestShardedExportContracts:
    """Validation, fallback, and planning contracts for streaming sharded export."""

    def test_unsharded_store_warns_and_falls_back(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Unsharded MDIO warns about work-in-progress obstore support and falls back to fsspec."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            ]
        )
        src_sgy = _write_synthetic_3d_segy(
            tmp_path / "unsharded.sgy",
            spec,
            inlines=[1, 2, 3, 4],
            crosslines=[10, 11, 12, 13],
            n_samples=8,
        )
        mdio_dir = tmp_path / "unsharded.mdio"
        with caplog.at_level(logging.WARNING, logger="mdio.segy.blocked_io"):
            segy_to_mdio(
                segy_spec=spec,
                mdio_template=_make_template("PostStack3DTime", (4, 4, 8), None),
                input_path=src_sgy,
                output_path=mdio_dir,
                overwrite=True,
                client="obstore",
            )
        assert any("working on this implementation" in rec.message for rec in caplog.records)

        caplog.clear()
        out_sgy = tmp_path / "out.sgy"
        with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_exporter"):
            mdio_to_segy(
                segy_spec=spec,
                input_path=mdio_dir,
                output_path=out_sgy,
                client="obstore",
            )
        assert any("working on this implementation" in rec.message for rec in caplog.records)
        assert _sha256(out_sgy) == _sha256(src_sgy)

    def test_client_dispatch_defaults_to_fsspec_and_validates_identifier(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``client=None`` stays on fsspec; ``client='obstore'`` opts in; invalid strings raise."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            ]
        )
        src_sgy = _write_synthetic_3d_segy(
            tmp_path / "dispatch.sgy",
            spec,
            inlines=[1, 2, 3, 4],
            crosslines=[10, 11, 12, 13],
            n_samples=8,
        )
        mdio_dir = tmp_path / "dispatch.mdio"

        # Default client=None must ingest sharded stores via fsspec/Zarr without invoking obstore.
        with patch("mdio.segy._shard_writer.ShardLayout.from_array") as mock_layout:
            segy_to_mdio(
                segy_spec=spec,
                mdio_template=_make_template("PostStack3DTime", (2, 2, 4), (4, 4, 8)),
                input_path=src_sgy,
                output_path=mdio_dir,
                overwrite=True,
            )
            mock_layout.assert_not_called()

        # Default client=None on export must not invoke obstore exporter.
        fsspec_out = tmp_path / "fsspec_out.sgy"
        with patch("mdio.converters.mdio.try_export_sharded_to_segy") as mock_fast:
            mdio_to_segy(segy_spec=spec, input_path=mdio_dir, output_path=fsspec_out)
            mock_fast.assert_not_called()
        assert _sha256(fsspec_out) == _sha256(src_sgy)

        # Invalid client strings fail fast with ValueError.
        with pytest.raises(ValueError, match="Unsupported client"):
            segy_to_mdio(
                segy_spec=spec,
                mdio_template=_make_template("PostStack3DTime", (2, 2, 4), (4, 4, 8)),
                input_path=src_sgy,
                output_path=tmp_path / "bad.mdio",
                overwrite=True,
                client="unknown",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="Unsupported client"):
            mdio_to_segy(
                segy_spec=spec,
                input_path=mdio_dir,
                output_path=tmp_path / "bad.sgy",
                client="unknown",  # type: ignore[arg-type]
            )

    def test_in_process_thread_fallback_and_atomic_cleanup_on_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Daemon/non-spawn contexts run via threads cleanly; worker errors leave no corrupt file."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        monkeypatch.setenv("MDIO__EXPORT__CPU_COUNT", "4")
        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            ]
        )
        src_sgy = _write_synthetic_3d_segy(
            tmp_path / "fallback.sgy",
            spec,
            inlines=list(range(1, 9)),
            crosslines=list(range(1, 9)),
            n_samples=12,
        )
        mdio_dir = tmp_path / "fallback.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("PostStack3DTime", (2, 2, 4), (4, 4, 8)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
            client="obstore",
        )

        # 1. Simulate a daemonic process (e.g. Dask/Celery worker) -> runs via ThreadPoolExecutor.
        daemon_out = tmp_path / "daemon_out.sgy"
        with patch.object(
            _shard_exporter.mp,
            "current_process",
            return_value=SimpleNamespace(daemon=True, pid=os.getpid()),
        ):
            used = try_export_sharded_to_segy(
                segy_spec=spec,
                input_path=UPath(mdio_dir),
                output_path=UPath(daemon_out),
            )
        assert used is True
        assert _sha256(daemon_out) == _sha256(src_sgy)

        # 2. Simulate spawn bootstrap RuntimeError -> falls back cleanly to in-process threads.
        boot_out = tmp_path / "boot_out.sgy"

        def _bootstrap_fail(*_args: object, **_kwargs: object) -> int:
            msg = (
                "An attempt has been made to start a new process before the "
                "current process has finished its bootstrapping phase."
            )
            raise RuntimeError(msg)

        with patch.object(_shard_exporter, "_run_process_tasks", side_effect=_bootstrap_fail):
            used_boot = try_export_sharded_to_segy(
                segy_spec=spec,
                input_path=UPath(mdio_dir),
                output_path=UPath(boot_out),
            )
        assert used_boot is True
        assert _sha256(boot_out) == _sha256(src_sgy)

        # 3. Mid-export failure must NOT leave output_path or stray .tmp files behind.
        failed_out = tmp_path / "failed_out.sgy"
        with (
            patch.object(_shard_exporter, "_run_export_tasks", side_effect=OSError("simulated I/O error")),
            pytest.raises(OSError, match="simulated I/O error"),
        ):
            try_export_sharded_to_segy(
                segy_spec=spec,
                input_path=UPath(mdio_dir),
                output_path=UPath(failed_out),
            )
        assert not failed_out.exists()
        assert list(tmp_path.glob(".failed_out.sgy.*.tmp")) == []

    def test_error_conditions_match_dask_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Empty mask, shape mismatch, and missing segy_file_header raise expected errors."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            ]
        )
        src_sgy = _write_synthetic_3d_segy(
            tmp_path / "err.sgy",
            spec,
            inlines=[1, 2, 3, 4],
            crosslines=[10, 11, 12, 13],
            n_samples=8,
        )
        mdio_dir = tmp_path / "err.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("PostStack3DTime", (2, 2, 4), (4, 4, 8)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
        )

        with pytest.raises(ValueError, match="Selection mask and trace mask shapes do not match"):
            try_export_sharded_to_segy(
                segy_spec=spec,
                input_path=UPath(mdio_dir),
                output_path=UPath(tmp_path / "mismatch.sgy"),
                selection_mask=np.ones((2, 2), dtype=bool),
            )

        with pytest.raises(ValueError, match="Live mask is empty"):
            try_export_sharded_to_segy(
                segy_spec=spec,
                input_path=UPath(mdio_dir),
                output_path=UPath(tmp_path / "empty.sgy"),
                selection_mask=np.zeros((4, 4), dtype=bool),
            )

        # Remove segy_file_header to confirm MDIOMissingVariableError.
        grp = zarr.open_group(mdio_dir, mode="r+")
        del grp["segy_file_header"]
        with pytest.raises(MDIOMissingVariableError):
            try_export_sharded_to_segy(
                segy_spec=spec,
                input_path=UPath(mdio_dir),
                output_path=UPath(tmp_path / "nohdr.sgy"),
            )

    def test_build_shard_tasks_offsets_and_ram_bounded_plan(self, tmp_path: Path) -> None:
        """_plan_live_mask_and_tasks produces exact C-order offsets and _plan_export bounds workers."""
        mask = np.array(
            [
                [1, 0, 1, 1, 0, 1],
                [0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 1, 0],
            ],
            dtype=bool,
        )
        _, tasks, _ = _plan_live_mask_and_tasks(mask, None, (2, 4))
        # Shard (0, 0) has 3 live traces in row 0; (0, 1) has 1 in row 0; (1, 0) has 2 in row 2; (1, 1) has 1 in row 2.
        by_coord = {t.shard_spatial: t for t in tasks}
        assert set(by_coord) == {(0, 0), (0, 1), (1, 0), (1, 1)}
        assert by_coord[(0, 0)].shard_row_start.tolist() == [0, 4]
        assert by_coord[(0, 1)].shard_row_start.tolist() == [3, 4]
        assert by_coord[(1, 0)].shard_row_start.tolist() == [4]
        assert by_coord[(1, 1)].shard_row_start.tolist() == [6]

        arr = zarr.create_array(
            store=tmp_path / "plan.zarr",
            shape=(512, 512, 2000),
            chunks=(64, 64, 64),
            shards=(256, 256, 256),
            dtype=np.float32,
            zarr_format=3,
        )
        layout = ShardLayout.from_array(arr)
        assert layout is not None

        class _FakeMem:
            total = 2 * 1024**3  # 2 GiB host
            available = 2 * 1024**3

        with patch.object(_shard_exporter, "virtual_memory", return_value=_FakeMem):
            plan = _plan_export(layout, n_samples=2000, num_tasks=64, export_cpus=32)
        assert 1 <= plan.num_workers < 32
        assert plan.blosc_threads >= 1

    def test_exported_file_respects_umask_and_sparse_header_reads(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Staged export honors process umask (not 0600) and matches Dask on sparse masks."""
        monkeypatch.setenv("MDIO__IMPORT__SAVE_SEGY_FILE_HEADER", "true")
        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            ]
        )
        src_sgy = _write_synthetic_3d_segy(
            tmp_path / "sparse.sgy",
            spec,
            inlines=list(range(1, 9)),
            crosslines=list(range(10, 18)),
            n_samples=8,
        )
        mdio_dir = tmp_path / "sparse.mdio"
        segy_to_mdio(
            segy_spec=spec,
            mdio_template=_make_template("PostStack3DTime", (2, 2, 4), (8, 8, 8)),
            input_path=src_sgy,
            output_path=mdio_dir,
            overwrite=True,
        )

        # Diagonal corners inside one 8x8 shard (4x4=16 inner blocks, only 2 live -> <50% bbox fill).
        sparse_mask = np.zeros((8, 8), dtype=bool)
        sparse_mask[0, 0] = True
        sparse_mask[7, 7] = True

        ref_file = tmp_path / "umask_ref.bin"
        ref_file.write_bytes(b"")
        expected_mode = ref_file.stat().st_mode & 0o777

        dask_out = tmp_path / "sparse_dask.sgy"
        fast_out = tmp_path / "sparse_fast.sgy"
        mdio_to_segy(segy_spec=spec, input_path=mdio_dir, output_path=dask_out, selection_mask=sparse_mask)
        mdio_to_segy(
            segy_spec=spec,
            input_path=mdio_dir,
            output_path=fast_out,
            selection_mask=sparse_mask,
            client="obstore",
        )

        assert fast_out.read_bytes() == dask_out.read_bytes()
        assert (fast_out.stat().st_mode & 0o777) == expected_mode

    @pytest.mark.parametrize(
        ("shape", "shard_shape", "window_bytes"),
        [
            # 1D spatial (2D PostStack) - forced multi-window
            ((19,), (4,), 8),
            # 2D spatial (3D PostStack) - forced multi-window
            ((9, 11), (3, 4), 33),
            # 3D spatial (4D Gather) - forced multi-window
            ((4, 5, 7), (2, 2, 3), 70),
            # 4D spatial (5D COCA / Shot-Receiver-Line with leading unit shard)
            ((3, 4, 3, 5), (1, 2, 2, 3), 60),
            # 5D spatial (6D OBN: leading 4 unit shards)
            ((2, 3, 2, 2, 6), (1, 1, 1, 1, 4), 24),
            # 5D spatial (6D Streamer Field: leading 2 unit shards, non-unit middle/trailing shards)
            ((2, 2, 5, 3, 6), (1, 1, 2, 2, 4), 72),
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
        if not np.any(mask):
            mask[(0,) * len(shape)] = True

        # Ground-truth global C-order trace rank for every live cell.
        flat_ranks = np.cumsum(mask.ravel(), dtype=np.int64) - 1
        rank_grid = flat_ranks.reshape(shape)

        # Verify both full-window and forced small multi-window sweeps produce identical exact ranks.
        for wb in (64 * 1024**2, window_bytes):
            _, tasks, _ = _plan_live_mask_and_tasks(mask, None, shard_shape, window_bytes=wb)
            visited = np.zeros(shape, dtype=bool)
            for task in tasks:
                sub_mask = mask[task.spatial_slices]
                assert np.any(sub_mask)
                assert not np.any(visited[task.spatial_slices])
                visited[task.spatial_slices] = True
                assert task.shard_row_start.shape == sub_mask.shape[:-1]

                # Check every live trace inside this shard resolves to its exact global C-order rank.
                for outer_idx in np.ndindex(sub_mask.shape[:-1]):
                    row = sub_mask[outer_idx]
                    live_last = np.flatnonzero(row)
                    base = int(task.shard_row_start[outer_idx])
                    for offset_in_row, last_local in enumerate(live_last):
                        global_coord = tuple(
                            s.start + idx
                            for s, idx in zip(task.spatial_slices, (*outer_idx, int(last_local)), strict=True)
                        )
                        assert base + offset_in_row == int(rank_grid[global_coord])

            # Every live cell across the entire N-D grid was covered by some shard task.
            assert np.all(visited[mask])

    def test_output_path_validation_aligned_across_backends(self, tmp_path: Path) -> None:
        """Directory targets and missing parents fail fast identically for fsspec and obstore."""
        spec = _make_spec(
            [
                HeaderField(name="inline", byte=189, format=ScalarType.INT32),
                HeaderField(name="crossline", byte=193, format=ScalarType.INT32),
            ]
        )
        unused_mdio = tmp_path / "unused.mdio"
        existing_dir = tmp_path / "existing_dir"
        existing_dir.mkdir()
        missing_parent_out = tmp_path / "no_such_dir" / "out.sgy"

        for client in (None, "obstore"):
            with pytest.raises(IsADirectoryError):
                mdio_to_segy(segy_spec=spec, input_path=unused_mdio, output_path=existing_dir, client=client)  # type: ignore[arg-type]
            with pytest.raises(FileNotFoundError):
                mdio_to_segy(segy_spec=spec, input_path=unused_mdio, output_path=missing_parent_out, client=client)  # type: ignore[arg-type]

        with (
            patch.object(_shard_exporter, "zarr_open_group") as mock_open,
            pytest.raises(IsADirectoryError),
        ):
            mdio_to_segy(segy_spec=spec, input_path=unused_mdio, output_path=existing_dir, client="obstore")
        mock_open.assert_not_called()

    def test_fallback_gates_cf_coding_pwrite_protocol_and_zarr_internals(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """CF coding, missing os.pwrite, non-local output, and missing Zarr internals fall back."""
        spec, mdio_dir = _ingest_small_3d_sharded(tmp_path, monkeypatch, tag="gates")

        with (
            patch.object(_shard_exporter, "os", SimpleNamespace()),
            caplog.at_level(logging.WARNING, logger="mdio.segy._shard_exporter"),
        ):
            assert not try_export_sharded_to_segy(spec, UPath(mdio_dir), tmp_path / "no_pwrite.sgy")
        assert "os.pwrite" in caplog.text

        caplog.clear()
        fake_remote = SimpleNamespace(protocol="s3", path="/bucket/out.sgy")
        with (
            patch("mdio.converters.mdio._normalize_path", side_effect=[UPath(mdio_dir), fake_remote]),
            patch("mdio.converters.mdio.try_export_sharded_to_segy") as mock_fast,
            patch("mdio.converters.mdio.open_mdio", side_effect=RuntimeError("reached_fallback")),
            caplog.at_level(logging.WARNING, logger="mdio.converters.mdio"),
            pytest.raises(RuntimeError, match="reached_fallback"),
        ):
            mdio_to_segy(spec, mdio_dir, fake_remote, client="obstore")  # type: ignore[arg-type]
        mock_fast.assert_not_called()
        assert "local output paths" in caplog.text

        caplog.clear()
        with (
            patch.object(_shard_writer, "_ZARR_INTERNALS_AVAILABLE", False),
            caplog.at_level(logging.WARNING, logger="mdio.segy._shard_writer"),
        ):
            assert not try_export_sharded_to_segy(spec, UPath(mdio_dir), tmp_path / "no_zarr_internals.sgy")
        assert "internals unavailable" in caplog.text

        grp = zarr.open_group(mdio_dir, mode="r+")
        var_name = grp.attrs["attributes"]["defaultVariableName"]
        for attr_key, attr_val in (("scale_factor", 2.0), ("add_offset", 1.0), ("_FillValue", -999.0)):
            grp[var_name].attrs[attr_key] = attr_val
            try:
                caplog.clear()
                with caplog.at_level(logging.WARNING, logger="mdio.segy._shard_exporter"):
                    assert not try_export_sharded_to_segy(spec, UPath(mdio_dir), tmp_path / f"cf_{attr_key}.sgy")
                assert "CF mask/scale coding" in caplog.text
            finally:
                del grp[var_name].attrs[attr_key]
