"""Unit tests for batched trace fetching and slabbed sample statistics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from segy.arrays import HeaderArray
from segy.factory import SegyFactory
from segy.schema import Endianness
from segy.schema import ScalarType as SegyScalarType
from segy.standards import get_segy_standard

from mdio.builder.schemas.v1.stats import SummaryStatistics
from mdio.segy import _trace_fetch
from mdio.segy._stats import StatsAccumulator
from mdio.segy._stats import summarize_samples
from mdio.segy._trace_fetch import fetch_trace_headers
from mdio.segy._trace_fetch import fetch_traces
from mdio.segy.file import SegyFileWrapper
from mdio.segy.parsers import parse_headers

if TYPE_CHECKING:
    from collections.abc import Buffer
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from segy.arrays import TraceArray

    type _SegyFixture = tuple[Path, SegyFileWrapper, TraceArray]


def _write_segy(
    path: Path,
    *,
    endianness: Endianness,
    data_format: SegyScalarType,
    num_traces: int = 24,
    num_samples: int = 16,
) -> SegyFileWrapper:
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

    return SegyFileWrapper(path, spec=spec)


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
        """Batched ``cat_ranges`` fetch matches ``SegyFileWrapper.trace`` and on-disk raw headers bit-for-bit."""
        segy_path = tmp_path / f"{endianness.value}_{data_format.value}.sgy"
        segy_file = _write_segy(
            segy_path,
            endianness=endianness,
            data_format=data_format,
        )
        # Non-contiguous indices to exercise run coalescing & ordering.
        indices = np.array([15, 2, 3, 4, 19, 10, 11], dtype=np.int64)
        order, traces, raw_headers = fetch_traces(segy_file, indices, keep_raw_headers=True)
        expected = segy_file.trace[indices[order].tolist()]

        assert raw_headers is not None
        assert raw_headers.dtype == np.dtype((np.void, 240))
        assert raw_headers.shape == (len(indices),)
        file_bytes = segy_path.read_bytes()
        trace_offset = int(segy_file.spec.trace.offset or 0)
        trace_itemsize = segy_file.spec.trace.dtype.itemsize
        for row, trace_idx in enumerate(indices[order]):
            start = trace_offset + int(trace_idx) * trace_itemsize
            assert raw_headers[row].tobytes() == file_bytes[start : start + 240]
        assert_array_equal(traces["header"], expected.header)
        assert_array_equal(traces["data"], expected.sample)

        streamed_headers = fetch_trace_headers(segy_file, (3, 19))
        assert_array_equal(streamed_headers, segy_file.trace[3:19].header)

    def test_short_read_raises_os_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Truncated range responses raise ``OSError``."""
        segy_file = _write_segy(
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
        segy_file = _write_segy(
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
        segy_file = _write_segy(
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
        """Scattered traces are read and decoded in bounded batches, not one trace at a time."""
        segy_file = _write_segy(
            tmp_path / "scattered.sgy",
            endianness=Endianness.BIG,
            data_format=SegyScalarType.FLOAT32,
            num_traces=24,
        )
        # 12 non-contiguous single-trace runs (>8 requests) fit well within FETCH_BATCH_BYTES.
        indices = np.arange(0, 24, 2, dtype=np.int64)
        orig_cat_ranges = segy_file.fs.cat_ranges
        orig_apply = segy_file.accessors.trace_decode_pipeline.apply
        batch_sizes: list[int] = []
        decode_sizes: list[int] = []

        def _recording_cat_ranges(
            paths: list[str], starts: list[int], ends: list[int], **kwargs: object
        ) -> list[bytes]:
            batch_sizes.append(len(starts))
            blobs: list[bytes] = orig_cat_ranges(paths, starts, ends, **kwargs)
            return blobs

        def _recording_apply(arr: np.ndarray) -> np.ndarray:
            decode_sizes.append(len(arr))
            return orig_apply(arr)

        monkeypatch.setattr(_trace_fetch, "FETCH_REQUEST_BYTES", 5 * segy_file.spec.trace.dtype.itemsize)
        monkeypatch.setattr(segy_file.fs, "cat_ranges", _recording_cat_ranges)
        monkeypatch.setattr(segy_file.accessors.trace_decode_pipeline, "apply", _recording_apply)
        order, traces, _ = fetch_traces(segy_file, indices)
        assert batch_sizes == [len(indices)]
        assert decode_sizes == [5, 5, 2]
        assert_array_equal(traces["data"], segy_file.trace[indices[order].tolist()].sample)


class TestFetchTraceHeaders:
    """``fetch_trace_headers`` handles empty ranges, bounds errors, short reads, and overrides."""

    def test_scan_propagates_open_error(self, tmp_path: Path) -> None:
        """A failed worker open must reach the caller as the original exception."""
        with pytest.raises(FileNotFoundError, match="missing.sgy"):
            parse_headers(
                {"url": tmp_path / "missing.sgy", "spec": None, "settings": None, "header_overrides": None},
                num_traces=1,
                progress_bar=False,
            )

    @pytest.mark.parametrize("num_traces", [0, 15])
    def test_parse_headers_in_process_fallback_preserves_order(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        num_traces: int,
    ) -> None:
        """When spawn is ineligible, parse_headers runs sequentially in-process and preserves order."""
        segy_path = tmp_path / "ordered_scan.sgy"
        segy_file = _write_segy(
            segy_path,
            endianness=Endianness.BIG,
            data_format=SegyScalarType.FLOAT32,
            num_traces=15,
        )
        expected = segy_file.header[:][["inline", "crossline"]][:num_traces]
        monkeypatch.setattr("mdio.segy._pool.can_spawn_pool", lambda *_args: False)
        monkeypatch.setattr(
            "mdio.segy._pool.ProcessPoolExecutor",
            lambda **_kwargs: pytest.fail("Should not spawn pool when can_spawn_pool is False"),
        )
        scanned = parse_headers(
            {"url": segy_path, "spec": segy_file.spec, "settings": None, "header_overrides": None},
            num_traces=num_traces,
            subset=("inline", "crossline"),
            block_size=4,
            progress_bar=False,
        )
        assert isinstance(scanned, HeaderArray)
        assert scanned.dtype == np.dtype([("inline", np.int32), ("crossline", np.int32)])
        assert_array_equal(scanned["inline"], expected["inline"])
        assert_array_equal(scanned["crossline"], expected["crossline"])

    def test_parse_headers_copies_each_block_before_advancing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reusing a worker buffer must not overwrite earlier rows."""

        def blocks(*_args: object) -> Iterator[HeaderArray]:
            block = HeaderArray(np.array([(1,), (2,)], dtype=[("inline", np.int32)]))
            yield block
            block["inline"][0] = 3
            yield block[:1]

        monkeypatch.setattr("mdio.segy.parsers.iter_tasks", blocks)
        scanned = parse_headers(
            {"url": "unused.sgy", "spec": None, "settings": None, "header_overrides": None},
            num_traces=3,
            block_size=2,
        )
        assert_array_equal(scanned["inline"], [1, 2, 3])

    @pytest.mark.parametrize("count", [0, 1, 3])
    def test_parse_headers_rejects_count_mismatch(self, monkeypatch: pytest.MonkeyPatch, count: int) -> None:
        """Missing or extra rows must not yield a partially initialized or truncated result."""
        block = HeaderArray(np.zeros(count, dtype=[("inline", np.int32)]))
        monkeypatch.setattr("mdio.segy.parsers.iter_tasks", lambda *_args: iter([block] if count else []))
        with pytest.raises(OSError, match="SEG-Y scan"):
            parse_headers(
                {"url": "unused.sgy", "spec": None, "settings": None, "header_overrides": None},
                num_traces=2,
            )

    def test_empty_and_out_of_bounds_ranges(self, tmp_path: Path) -> None:
        """Empty trace ranges decode cleanly; invalid bounds raise IndexError."""
        segy_file = _write_segy(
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
        segy_file = _write_segy(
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


class _BufferOnly:
    """PEP 688 buffer-protocol object omitting ``__len__``."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __buffer__(self, _flags: int) -> memoryview:
        return memoryview(self._payload)


def _forbid_fallback(*_args: object, **_kwargs: object) -> list[Buffer]:
    pytest.fail("Unexpected fallback reader")


def _failed_read(_starts: list[int], _ends: list[int]) -> list[Buffer]:
    msg = "Storage read failed"
    raise RuntimeError(msg)


class TestObstoreRangeReader:
    """Direct ``obstore_reader`` buffer acceptance, batching, and error propagation."""

    @pytest.fixture
    def segy_20(self, tmp_path: Path) -> _SegyFixture:
        """Create a 20-trace SEG-Y file and snapshot its reference traces."""
        path = tmp_path / "hook.sgy"
        segy_file = _write_segy(path, endianness=Endianness.BIG, data_format=SegyScalarType.FLOAT32, num_traces=20)
        return path, segy_file, segy_file.trace[:]

    @staticmethod
    def _assert_matches(segy_file: SegyFileWrapper, ref_traces: TraceArray, indices: np.ndarray) -> None:
        order, traces, raw_headers = fetch_traces(segy_file, indices, keep_raw_headers=True)
        expected = ref_traces[indices[order]]
        assert raw_headers is not None
        assert_array_equal(order, np.argsort(indices, kind="stable"))
        assert_array_equal(traces["header"], expected.header)
        assert_array_equal(traces["data"], expected.sample)
        assert_array_equal(fetch_trace_headers(segy_file, (2, 18)), ref_traces[2:18].header)

    @pytest.mark.parametrize(
        "wrap",
        [
            bytearray,
            _BufferOnly,
            lambda b: memoryview(np.frombuffer(b, dtype=np.uint32)),
        ],
    )
    def test_obstore_reader_buffers_and_batching(
        self,
        segy_20: _SegyFixture,
        monkeypatch: pytest.MonkeyPatch,
        wrap: Callable[[bytes], Buffer],
    ) -> None:
        """``obstore_reader`` accepts PEP 688 buffers and batches without calling ``fs.cat_ranges``."""
        path, segy_file, ref_traces = segy_20
        raw = path.read_bytes()
        calls: list[int] = []

        def _reader(starts: list[int], ends: list[int]) -> list[Buffer]:
            calls.append(len(starts))
            return [wrap(raw[s:e]) for s, e in zip(starts, ends, strict=True)]

        monkeypatch.setattr(segy_file, "obstore_reader", _reader)
        monkeypatch.setattr(segy_file.fs, "cat_ranges", _forbid_fallback)
        monkeypatch.setattr(_trace_fetch, "FETCH_BATCH_BYTES", 2 * segy_file.spec.trace.dtype.itemsize)
        self._assert_matches(segy_file, ref_traces, np.array([16, 0, 8, 4, 12], dtype=np.int64))
        assert calls[:3] == [2, 2, 1]

    @pytest.mark.parametrize(
        "case",
        [
            (_failed_read, RuntimeError, "Storage read failed"),
            (lambda _s, _e: [b"x", b"x", b"x"], OSError, "Short read from"),
            (lambda s, e: [b"\x00" * (e[0] - s[0] + 1), b"", b""], OSError, "Overlong read from"),
            (lambda _s, _e: [b""], OSError, "Mismatched range count"),
            (lambda _s, _e: [None, None, None], TypeError, None),
        ],
    )
    def test_reader_errors_fail_loudly(
        self,
        segy_20: _SegyFixture,
        monkeypatch: pytest.MonkeyPatch,
        case: tuple[Callable[[list[int], list[int]], object], type[Exception], str | None],
    ) -> None:
        """Reader exceptions and invalid responses fail loudly without calling ``fs.cat_ranges``."""
        _, segy_file, _ = segy_20
        reader, exc_type, match = case
        monkeypatch.setattr(segy_file, "obstore_reader", reader)
        monkeypatch.setattr(segy_file.fs, "cat_ranges", _forbid_fallback)
        with pytest.raises(exc_type, match=match):
            fetch_traces(segy_file, np.array([0, 4, 8], dtype=np.int64))
        if exc_type is RuntimeError:
            with pytest.raises(exc_type, match=match):
                fetch_trace_headers(segy_file, (0, 6))

    def test_real_obstore_reader(self, segy_20: _SegyFixture, monkeypatch: pytest.MonkeyPatch) -> None:
        """Real ``SegyFileWrapper(..., use_obstore=True).obstore_reader`` bypasses ``fs.cat_ranges``."""
        pytest.importorskip("obstore")
        path, segy_file, ref_traces = segy_20
        direct = SegyFileWrapper(path, spec=segy_file.spec, use_obstore=True)
        assert callable(direct.obstore_reader)
        monkeypatch.setattr(direct.fs, "cat_ranges", _forbid_fallback)
        monkeypatch.setattr(_trace_fetch, "FETCH_REQUEST_BYTES", 4 * direct.spec.trace.dtype.itemsize)
        self._assert_matches(direct, ref_traces, np.array([17, 1, 2, 11, 5, 19], dtype=np.int64))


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

    def test_nonfinite_samples_do_not_invalidate_stats_metadata(self) -> None:
        """Only finite, non-zero samples contribute to statsV1, without changing stored amplitudes."""
        samples = np.array([[0.0, 2.0, np.nan], [3.0, np.inf, -np.inf]], dtype=np.float32)
        samples.flags.writeable = False
        summary = summarize_samples(samples, slab=1)
        assert summary is not None
        acc = StatsAccumulator()
        acc.add(summary)
        stats = SummaryStatistics.model_validate_json(acc.finalize().model_dump_json())
        assert (stats.count, stats.min, stats.max, stats.sum, stats.sum_squares) == (2, 2, 3, 5, 13)
        assert summarize_samples(np.array([np.nan, np.inf, -np.inf])) is None

    def test_stats_independent_of_spatial_grouping(self) -> None:
        """A dense shard and its streaming inner chunks must retain the same small contributions."""
        samples = np.array([[1e20], [1], [-1e20], [1]], dtype=np.float32)
        results = []
        for groups in (1, 2, 4):
            acc = StatsAccumulator()
            for block in reversed(np.split(samples, groups)):
                summary = summarize_samples(block)
                assert summary is not None
                acc.add(summary)
            results.append(acc.finalize())
        assert results[0].sum == 2.0
        assert results[0] == results[1] == results[2]

    def test_compacted_worker_stats_keep_cancellation_residuals(self) -> None:
        """Multiple compactions and a worker handoff must preserve low bits."""
        worker = StatsAccumulator()
        worker.add(summarize_samples(np.array([1e20])))
        unit = summarize_samples(np.array([1.0]))
        for _ in range(4096):
            worker.add(unit)
        summary = worker.summary()
        assert summary is not None
        assert len(summary.sum_parts) <= 2
        parent = StatsAccumulator()
        parent.add(summary)
        parent.add(summarize_samples(np.array([-1e20])))
        assert parent.finalize().sum == 4096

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
