"""Unit tests for batched trace fetching and slabbed sample statistics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from segy.factory import SegyFactory
from segy.schema import Endianness
from segy.schema import ScalarType as SegyScalarType
from segy.standards import get_segy_standard

from mdio.segy._stats import StatsAccumulator
from mdio.segy._stats import summarize_samples
from mdio.segy._trace_fetch import fetch_trace_headers
from mdio.segy._trace_fetch import fetch_traces
from mdio.segy.file import SegyFileWrapper

if TYPE_CHECKING:
    from pathlib import Path


def _write_segy(
    path: Path,
    *,
    endianness: Endianness,
    data_format: SegyScalarType,
    num_traces: int = 24,
    num_samples: int = 16,
) -> tuple[SegyFileWrapper, np.ndarray]:
    """Create a small SEG-Y file with deterministic trace amplitudes."""
    spec = get_segy_standard(1.0)
    spec.endianness = endianness
    spec.trace.data.format = data_format
    factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=num_samples)

    headers = factory.create_trace_header_template(num_traces)
    rng = np.random.default_rng(7)
    samples = rng.uniform(-10.0, 10.0, size=(num_traces, num_samples)).astype(np.float32)
    for idx in range(num_traces):
        headers["inline"][idx] = 100 + idx // 6
        headers["crossline"][idx] = 200 + idx % 6

    with path.open("wb") as fp:
        fp.write(factory.create_textual_header())
        fp.write(factory.create_binary_header())
        fp.write(factory.create_traces(headers, samples))

    return SegyFileWrapper(path, spec=spec), samples


class TestFetchTraces:
    """``fetch_traces`` decodes all endianness/format variants and handles errors safely."""

    @pytest.mark.parametrize(
        ("endianness", "data_format"),
        [
            (Endianness.BIG, SegyScalarType.IBM32),
            (Endianness.BIG, SegyScalarType.FLOAT32),
            (Endianness.LITTLE, SegyScalarType.IBM32),
            (Endianness.LITTLE, SegyScalarType.FLOAT32),
        ],
    )
    def test_fetch_matches_segy_file_reader(
        self,
        tmp_path: Path,
        endianness: Endianness,
        data_format: SegyScalarType,
    ) -> None:
        """Batched ``cat_ranges`` fetch matches ``SegyFileWrapper.trace`` bit-for-bit."""
        segy_file, _ = _write_segy(
            tmp_path / f"{endianness.value}_{data_format.value}.sgy",
            endianness=endianness,
            data_format=data_format,
        )
        # Non-contiguous indices to exercise run coalescing & ordering.
        indices = np.array([15, 2, 3, 4, 19, 10, 11], dtype=np.int64)
        order, traces, raw_headers = fetch_traces(segy_file, indices, keep_raw_headers=True)
        expected = segy_file.trace[indices[order].tolist()]

        assert raw_headers is not None
        assert raw_headers.shape == (len(indices),)
        assert_array_equal(traces["header"], expected.header)
        assert_array_equal(traces["data"], expected.sample)

        streamed_headers = fetch_trace_headers(segy_file, (3, 19))
        assert_array_equal(streamed_headers, segy_file.trace[3:19].header)

    def test_short_read_raises_os_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Truncated range responses raise ``OSError``."""
        segy_file, _ = _write_segy(
            tmp_path / "short.sgy",
            endianness=Endianness.BIG,
            data_format=SegyScalarType.FLOAT32,
            num_traces=16,
        )
        orig_cat_ranges = segy_file.fs.cat_ranges

        def _truncated_cat_ranges(*args: object, **kwargs: object) -> list[bytes]:
            blobs = orig_cat_ranges(*args, **kwargs)
            return [blobs[0][:-1], *blobs[1:]]

        monkeypatch.setattr(segy_file.fs, "cat_ranges", _truncated_cat_ranges)
        with pytest.raises(OSError, match="Short read from"):
            fetch_traces(segy_file, np.array([0, 4, 8], dtype=np.int64))

    def test_widening_decode_transform_allocates_output_buffer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When a decode transform changes ``itemsize``, ``fetch_traces`` does not view-corrupt."""
        segy_file, _ = _write_segy(
            tmp_path / "widen.sgy",
            endianness=Endianness.BIG,
            data_format=SegyScalarType.FLOAT32,
            num_traces=12,
        )
        orig_apply = segy_file.accessors.trace_decode_pipeline.apply

        def _widening_apply(arr: np.ndarray) -> np.ndarray:
            decoded = orig_apply(arr)
            wider_dtype = np.dtype(
                [("header", decoded["header"].dtype), ("data", np.float64, decoded["data"].shape[1:])]
            )
            out = np.empty(decoded.shape, dtype=wider_dtype)
            out["header"] = decoded["header"]
            out["data"] = decoded["data"].astype(np.float64)
            return out

        indices = np.array([5, 1, 2, 9], dtype=np.int64)
        ref_order = np.argsort(indices, kind="stable")
        expected = segy_file.trace[indices[ref_order].tolist()]

        monkeypatch.setattr(segy_file.accessors.trace_decode_pipeline, "apply", _widening_apply)
        order, traces, _ = fetch_traces(segy_file, indices)

        assert_array_equal(order, ref_order)
        assert traces["data"].dtype == np.float64
        assert_array_equal(traces["header"], expected.header)
        assert_array_equal(traces["data"], expected.sample.astype(np.float64))

    def test_empty_and_out_of_bounds_indexes(self, tmp_path: Path) -> None:
        """Empty index arrays decode cleanly and negative/out-of-range indexes raise IndexError."""
        segy_file, _ = _write_segy(
            tmp_path / "bounds.sgy",
            endianness=Endianness.BIG,
            data_format=SegyScalarType.IBM32,
            num_traces=8,
        )
        order, traces, raw = fetch_traces(segy_file, np.array([], dtype=np.int64), keep_raw_headers=True)
        assert order.size == 0
        assert traces.size == 0
        assert traces["data"].dtype == np.float32
        assert raw is not None
        assert raw.size == 0

        with pytest.raises(IndexError, match="out of bounds"):
            fetch_traces(segy_file, np.array([-1, 0], dtype=np.int64))
        with pytest.raises(IndexError, match="out of bounds"):
            fetch_traces(segy_file, np.array([0, 8], dtype=np.int64))

    def test_batches_non_contiguous_runs_by_byte_budget(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Small non-contiguous runs within the byte budget coalesce into one ``cat_ranges`` call."""
        segy_file, _ = _write_segy(
            tmp_path / "scattered.sgy",
            endianness=Endianness.BIG,
            data_format=SegyScalarType.FLOAT32,
            num_traces=24,
        )
        # 12 non-contiguous single-trace runs (>8 requests) fit well within FETCH_BATCH_BYTES.
        indices = np.arange(0, 24, 2, dtype=np.int64)
        orig_cat_ranges = segy_file.fs.cat_ranges
        batch_sizes: list[int] = []

        def _recording_cat_ranges(
            paths: list[str], starts: list[int], ends: list[int], **kwargs: object
        ) -> list[bytes]:
            batch_sizes.append(len(starts))
            blobs: list[bytes] = orig_cat_ranges(paths, starts, ends, **kwargs)
            return blobs

        monkeypatch.setattr(segy_file.fs, "cat_ranges", _recording_cat_ranges)
        order, traces, _ = fetch_traces(segy_file, indices)
        assert batch_sizes == [len(indices)]
        assert_array_equal(traces["data"], segy_file.trace[indices[order].tolist()].sample)


class TestFetchTraceHeaders:
    """``fetch_trace_headers`` handles empty ranges, bounds errors, short reads, and overrides."""

    def test_empty_and_out_of_bounds_ranges(self, tmp_path: Path) -> None:
        """Empty trace ranges decode cleanly; invalid bounds raise IndexError."""
        segy_file, _ = _write_segy(
            tmp_path / "hdr_bounds.sgy",
            endianness=Endianness.BIG,
            data_format=SegyScalarType.FLOAT32,
            num_traces=8,
        )
        empty = fetch_trace_headers(segy_file, (4, 4))
        assert empty.size == 0
        assert empty.dtype == segy_file.header[0:1].dtype

        for bad_range in ((-1, 2), (5, 3), (0, 9)):
            with pytest.raises(IndexError, match="out of bounds"):
                fetch_trace_headers(segy_file, bad_range)

    def test_short_read_raises_os_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Truncated range responses during header scans raise ``OSError``."""
        segy_file, _ = _write_segy(
            tmp_path / "hdr_short.sgy",
            endianness=Endianness.BIG,
            data_format=SegyScalarType.FLOAT32,
            num_traces=12,
        )
        orig_cat_ranges = segy_file.fs.cat_ranges

        def _truncated(*args: object, **kwargs: object) -> list[bytes]:
            blobs = orig_cat_ranges(*args, **kwargs)
            return [blobs[0][:-1], *blobs[1:]]

        monkeypatch.setattr(segy_file.fs, "cat_ranges", _truncated)
        with pytest.raises(OSError, match="Short read from"):
            fetch_trace_headers(segy_file, (0, 8))


class TestSummarizeAndAccumulateStats:
    """Row-slab ``summarize_samples`` and ``StatsAccumulator`` match masked-array semantics."""

    def test_matches_masked_reference(self) -> None:
        """Matches count, min, max, sum, and sum_squares with zeros excluded."""
        rng = np.random.default_rng(123)
        samples = rng.standard_normal((310, 64)).astype(np.float32)
        samples[::11, ::7] = 0.0

        summary = summarize_samples(samples)
        assert summary is not None
        masked = np.ma.masked_values(samples, 0.0, atol=1e-8)
        valid = masked.compressed().astype(np.float64)

        assert summary.count == valid.size
        assert summary.min == float(valid.min())
        assert summary.max == float(valid.max())
        assert_allclose(summary.sum, float(valid.sum()), rtol=1e-6)
        assert_allclose(summary.sum_squares, float(np.sum(valid * valid)), rtol=1e-6)

    def test_preserves_nan_like_masked_values(self) -> None:
        """``NaN`` samples are retained (not dropped) and propagate like ``np.ma.masked_values``."""
        samples = np.array([[0.0, 2.0, np.nan], [3.0, 0.0, 4.0]], dtype=np.float32)
        summary = summarize_samples(samples, slab=1)
        assert summary is not None
        masked = np.ma.masked_values(samples, 0.0, atol=1e-8)

        assert summary.count == int(masked.count())
        assert np.isnan(summary.min)
        assert np.isnan(summary.max)
        assert np.isnan(summary.sum)
        assert np.isnan(summary.sum_squares)

    def test_accumulator_does_not_clamp_positive_min_to_zero(self) -> None:
        """Accumulating all-positive summaries keeps the true minimum instead of clamping to 0."""
        s1 = summarize_samples(np.array([[10.0, 20.0]], dtype=np.float32))
        s2 = summarize_samples(np.array([[5.0, 30.0]], dtype=np.float32))
        assert s1 is not None
        assert s2 is not None
        acc = StatsAccumulator()
        acc.add(s1)
        acc.add(s2)
        merged = acc.finalize()
        assert merged.min == 5.0
        assert merged.max == 30.0
        assert merged.count == 4

    def test_shuffled_order_and_slab_size_are_bit_exact(self) -> None:
        """Per-trace ``math.fsum`` produces bit-identical sums under arbitrary row order and slabs."""
        rng = np.random.default_rng(99)
        samples = rng.standard_normal((300, 40)).astype(np.float32)
        samples[::9, ::5] = 0.0
        perm = rng.permutation(samples.shape[0])

        s_ref = summarize_samples(samples, slab=128)
        s_shuf = summarize_samples(samples[perm], slab=37)
        assert s_ref == s_shuf

    def test_all_zero_returns_none(self) -> None:
        """All-zero arrays return None."""
        samples = np.zeros((10, 8), dtype=np.float32)
        assert summarize_samples(samples) is None

    @pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32])
    def test_signed_integer_min_is_not_masked_as_zero(self, dtype: type[np.signedinteger]) -> None:
        """Signed integer minimums (where ``np.abs`` overflows) are retained rather than masked."""
        min_val = int(np.iinfo(dtype).min)
        samples = np.array([[min_val, 0, 10]], dtype=dtype)
        summary = summarize_samples(samples)
        assert summary is not None
        assert summary.count == 2
        assert summary.min == float(min_val)
        assert summary.max == 10.0
        assert summary.sum == float(min_val + 10)
