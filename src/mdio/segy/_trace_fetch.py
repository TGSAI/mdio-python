"""Batched in-place SEG-Y trace fetching for streaming sharded ingestion.

Unlike ``segy.TraceIndexer.fetch`` — which downloads all byte ranges for a block, concatenates
them into one raw buffer, decodes into a second array, and fancy-indexes into a third (~4x peak
memory per inner-chunk column) — this reader coalesces adjacent traces into bounded 8 MiB ranges
and decodes each batch directly into one preallocated array in ascending file order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np
from segy.arrays import HeaderArray

if TYPE_CHECKING:
    from collections.abc import Buffer
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from segy import SegyFile

    type _RangeBufferReader = Callable[[list[int], list[int]], Sequence[Buffer]]


# One range request is at most 8 MiB of whole traces.
FETCH_REQUEST_BYTES = 8 * 1024**2
# Peak raw-blob byte budget per range-read batch (64 MiB). Packing runs by byte budget keeps
# contiguous 8 MiB reads at 8 concurrent requests while letting smaller non-contiguous runs
# pipeline together inside async filesystems (e.g. s3fs) or direct range readers without extra
# round-trip barriers.
FETCH_BATCH_BYTES = 8 * FETCH_REQUEST_BYTES


def _resolve_range_reader(segy_file: SegyFile) -> _RangeBufferReader:
    """Resolve the byte-range reader for ``segy_file`` with optional direct buffer support."""
    direct = getattr(segy_file, "read_range_buffers", None)
    if callable(direct):
        return cast("_RangeBufferReader", direct)

    # Narrow compatibility with experimental segy builds that attach StorageBackend on `_storage`.
    storage = getattr(segy_file, "_storage", None)
    compat = getattr(storage, "read_range_buffers", None)
    if callable(compat):
        return cast("_RangeBufferReader", compat)

    # Released segy versions have no range hook. MDIO's wrapper binds one
    # lazily when the caller selected client="obstore".
    reader = getattr(segy_file, "obstore_reader", None)
    if callable(reader):
        return cast("_RangeBufferReader", reader)

    def _fsspec_read_ranges(starts: list[int], ends: list[int]) -> Sequence[Buffer]:
        blobs: list[bytes] = segy_file.fs.cat_ranges(
            [segy_file.url] * len(starts),
            starts,
            ends,
            on_error="raise",
        )
        return blobs

    return _fsspec_read_ranges


type _TraceRun = tuple[int, int, int]  # output row, first trace on disk, trace count


def _batch_runs(runs: list[_TraceRun], itemsize: int) -> Iterator[list[_TraceRun]]:
    start = 0
    batch_bytes = 0
    for i, (_, _, count) in enumerate(runs):
        run_bytes = count * itemsize
        if i > start and batch_bytes + run_bytes > FETCH_BATCH_BYTES:
            yield runs[start:i]
            start = i
            batch_bytes = 0
        batch_bytes += run_bytes
    if start < len(runs):
        yield runs[start:]


def _iter_fetched_runs(
    segy_file: SegyFile,
    runs: list[_TraceRun],
    itemsize: int,
) -> Iterator[tuple[int, int, NDArray[np.uint8]]]:
    """Fetch ``(row, first_trace, count)`` runs in byte-bounded range-read batches."""
    trace_offset = int(segy_file.spec.trace.offset or 0)
    read_ranges = _resolve_range_reader(segy_file)
    for current_batch in _batch_runs(runs, itemsize):
        starts = [trace_offset + first_trace * itemsize for _, first_trace, _ in current_batch]
        ends = [start + count * itemsize for start, (_, _, count) in zip(starts, current_batch, strict=True)]
        blobs = read_ranges(starts, ends)
        if len(blobs) != len(current_batch):
            msg = (
                f"Mismatched range count from {segy_file.url}: expected {len(current_batch)} buffers, got {len(blobs)}."
            )
            raise OSError(msg)
        for (row, _, count), blob in zip(current_batch, blobs, strict=True):
            expected = count * itemsize
            raw = np.frombuffer(blob, dtype=np.uint8)
            if raw.size != expected:
                kind = "Short read" if raw.size < expected else "Overlong read"
                msg = f"{kind} from {segy_file.url}: expected {expected} bytes, got {raw.size}."
                raise OSError(msg)
            yield row, count, raw
        del blobs


def plan_trace_runs(sorted_traces: np.ndarray, max_traces: int) -> list[tuple[int, int]]:
    """Split ascending trace indexes into runs of consecutive traces.

    Args:
        sorted_traces: Trace indexes in ascending order.
        max_traces: Upper bound on traces per run. Values below 1 are treated as 1.

    Returns:
        ``(first_row, row_count)`` pairs into ``sorted_traces``. Each run is one contiguous
        byte range in the SEG-Y file.
    """
    if sorted_traces.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(sorted_traces) != 1) + 1
    bounds = [0, *breaks.tolist(), int(sorted_traces.size)]
    step = max(1, max_traces)
    runs: list[tuple[int, int]] = []
    for run_start, run_stop in zip(bounds[:-1], bounds[1:], strict=True):
        runs.extend((row, min(step, run_stop - row)) for row in range(run_start, run_stop, step))
    return runs


def fetch_trace_headers(segy_file: SegyFile, trace_range: tuple[int, int]) -> HeaderArray:
    """Stream contiguous trace ranges and decode only trace headers without decoding samples.

    Preserves cloud-native contiguous ~8 MiB range reads while bounding raw resident memory to
    one batch (``FETCH_BATCH_BYTES``) and avoiding full-block concatenation, fancy-index copies,
    and throwaway sample decoding. Raises ``OSError`` via :func:`_iter_fetched_runs` on short or
    mismatched reads.

    Args:
        segy_file: Open SEG-Y file.
        trace_range: Half-open ``(start, stop)`` trace index range.

    Returns:
        Decoded :class:`HeaderArray` for ``slice(start, stop)``.

    Raises:
        IndexError: If ``trace_range`` is out of bounds for ``segy_file.num_traces``.
    """
    start_idx, stop_idx = trace_range
    if start_idx < 0 or stop_idx < start_idx or stop_idx > segy_file.num_traces:
        msg = (
            f"Trace range [{start_idx}, {stop_idx}) out of bounds for {segy_file.url} "
            f"(num_traces={segy_file.num_traces})."
        )
        raise IndexError(msg)

    n_traces = stop_idx - start_idx
    trace_dtype = segy_file.spec.trace.dtype
    header_dtype = segy_file.spec.trace.header.dtype
    headers = np.empty(n_traces, dtype=header_dtype)
    if n_traces == 0:
        return HeaderArray(segy_file.accessors.header_decode_pipeline.apply(headers))

    itemsize = trace_dtype.itemsize
    header_field = trace_dtype.fields["header"] if trace_dtype.fields is not None else None
    header_offset = int(header_field[1]) if header_field is not None else 0
    header_itemsize = header_dtype.itemsize
    header_bytes = headers.view(np.uint8).reshape(n_traces, header_itemsize)

    step = max(1, FETCH_REQUEST_BYTES // itemsize)
    runs = [(row, start_idx + row, min(step, n_traces - row)) for row in range(0, n_traces, step)]

    for row, count, raw in _iter_fetched_runs(segy_file, runs, itemsize):
        raw_traces = raw.reshape(count, itemsize)
        header_bytes[row : row + count] = raw_traces[:, header_offset : header_offset + header_itemsize]

    decoded = segy_file.accessors.header_decode_pipeline.apply(headers)
    return HeaderArray(decoded)


def fetch_traces(
    segy_file: SegyFile,
    trace_indexes: np.ndarray,
    *,
    keep_raw_headers: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fetch and decode traces into one preallocated array in ascending file order.

    Contiguous trace indexes are coalesced into bounded byte ranges and read via
    ``read_range_buffers`` when available, falling back to ``fs.cat_ranges`` (which executes
    batches concurrently on async cloud filesystems). When the decoded dtype keeps the same
    itemsize as the raw SEG-Y trace dtype, decoding happens in place; widening transforms fall
    back to a dedicated output buffer. Raises ``OSError`` via :func:`_iter_fetched_runs` on short
    or mismatched reads.

    Args:
        segy_file: Open SEG-Y file.
        trace_indexes: Trace indexes to fetch, in any order.
        keep_raw_headers: Also return the undecoded header bytes.

    Returns:
        ``(order, traces, raw_headers)``. Row ``i`` of ``traces`` and ``raw_headers`` is trace
        ``trace_indexes[order[i]]``. ``raw_headers`` is None unless requested.

    Raises:
        IndexError: If any trace index is negative or outside ``[0, segy_file.num_traces)``.
    """
    order = np.argsort(trace_indexes, kind="stable")
    sorted_traces = trace_indexes[order].astype(np.int64, copy=False)
    trace_dtype = segy_file.spec.trace.dtype
    itemsize = trace_dtype.itemsize
    pipeline = segy_file.accessors.trace_decode_pipeline

    traces = np.empty(sorted_traces.size, dtype=trace_dtype)
    raw_headers = (
        np.empty(sorted_traces.size, dtype=np.dtype((np.void, segy_file.spec.trace.header.itemsize)))
        if keep_raw_headers
        else None
    )
    if sorted_traces.size == 0:
        return order, pipeline.apply(traces), raw_headers
    if int(sorted_traces[0]) < 0 or int(sorted_traces[-1]) >= segy_file.num_traces:
        msg = (
            f"Trace index out of bounds for {segy_file.url} "
            f"(num_traces={segy_file.num_traces}, min={int(sorted_traces[0])}, max={int(sorted_traces[-1])})."
        )
        raise IndexError(msg)
    trace_bytes = traces.view(np.uint8)
    runs = [
        (row, int(sorted_traces[row]), count)
        for row, count in plan_trace_runs(sorted_traces, FETCH_REQUEST_BYTES // itemsize)
    ]

    decoded_dtype: np.dtype[Any] = trace_dtype
    out_traces: np.ndarray | None = None

    for row, count, raw in _iter_fetched_runs(segy_file, runs, itemsize):
        rows = slice(row, row + count)
        # Copy through a byte view: structured assignment skips unnamed header bytes, so raw
        # headers would otherwise carry uninitialized padding.
        trace_bytes[row * itemsize : (row + count) * itemsize] = raw
        if raw_headers is not None:
            raw_headers[rows] = traces[rows]["header"].view(raw_headers.dtype)
        decoded = pipeline.apply(traces[rows])
        decoded_dtype = decoded.dtype
        if decoded_dtype.itemsize != itemsize:
            if out_traces is None:
                out_traces = np.empty(sorted_traces.size, dtype=decoded_dtype)
            out_traces[rows] = decoded
        elif not np.shares_memory(decoded, traces):
            traces.view(decoded_dtype)[rows] = decoded

    result = out_traces if out_traces is not None else traces.view(decoded_dtype)
    return order, result, raw_headers
