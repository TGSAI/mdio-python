"""Batched in-place SEG-Y trace fetching for streaming sharded ingestion.

Unlike ``segy.TraceIndexer.fetch`` — which downloads all byte ranges for a block, concatenates
them into one raw buffer, decodes into a second array, and fancy-indexes into a third (~4x peak
memory per inner-chunk column) — this reader coalesces adjacent traces into bounded 8 MiB ranges
and decodes each batch directly into one preallocated array in ascending file order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from segy.arrays import HeaderArray

if TYPE_CHECKING:
    from collections.abc import Iterator

    from segy import SegyFile

# One range request is at most 8 MiB of whole traces.
FETCH_REQUEST_BYTES = 8 * 1024**2
# Peak raw-blob byte budget per `fs.cat_ranges` batch (64 MiB). Packing runs by byte budget keeps
# contiguous 8 MiB reads at 8 concurrent requests while letting smaller non-contiguous runs
# pipeline together inside async filesystems (e.g. s3fs) without extra round-trip barriers.
FETCH_BATCH_BYTES = 8 * FETCH_REQUEST_BYTES


def _iter_run_batches(
    runs: list[tuple[int, int]],
    itemsize: int,
    max_bytes: int = FETCH_BATCH_BYTES,
) -> Iterator[list[tuple[int, int]]]:
    """Group ``(row, count)`` runs into batches whose combined raw bytes fit within ``max_bytes``."""
    batch: list[tuple[int, int]] = []
    batch_bytes = 0
    for run in runs:
        run_bytes = run[1] * itemsize
        if batch and batch_bytes + run_bytes > max_bytes:
            yield batch
            batch = [run]
            batch_bytes = run_bytes
        else:
            batch.append(run)
            batch_bytes += run_bytes
    if batch:
        yield batch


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


def _read_ranges(segy_file: SegyFile, starts: list[int], ends: list[int]) -> list[bytes]:
    """Fetch byte ranges concurrently via fsspec ``cat_ranges``."""
    blobs: list[bytes] = segy_file.fs.cat_ranges([segy_file.url] * len(starts), starts, ends, on_error="raise")
    return blobs


def fetch_trace_headers(segy_file: SegyFile, trace_range: tuple[int, int]) -> HeaderArray:
    """Stream contiguous trace ranges and decode only trace headers without decoding samples.

    Preserves cloud-native contiguous ~8 MiB range reads while bounding raw resident memory to
    one batch (``FETCH_BATCH_BYTES``) and avoiding full-block
    concatenation, fancy-index copies, and throwaway sample decoding.

    Args:
        segy_file: Open SEG-Y file.
        trace_range: Half-open ``(start, stop)`` trace index range.

    Returns:
        Decoded :class:`HeaderArray` for ``slice(start, stop)``.

    Raises:
        IndexError: If ``trace_range`` is out of bounds for ``segy_file.num_traces``.
        OSError: If a range read returns fewer or more bytes than requested.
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

    trace_offset = int(segy_file.spec.trace.offset)
    itemsize = trace_dtype.itemsize
    header_field = trace_dtype.fields["header"] if trace_dtype.fields is not None else None
    header_offset = int(header_field[1]) if header_field is not None else 0
    header_itemsize = header_dtype.itemsize
    header_bytes = headers.view(np.uint8).reshape(n_traces, header_itemsize)

    step = max(1, FETCH_REQUEST_BYTES // itemsize)
    runs = [(row, min(step, n_traces - row)) for row in range(0, n_traces, step)]

    for batch in _iter_run_batches(runs, itemsize):
        starts = [trace_offset + (start_idx + row) * itemsize for row, _ in batch]
        ends = [start + count * itemsize for start, (_, count) in zip(starts, batch, strict=True)]
        blobs = _read_ranges(segy_file, starts, ends)
        for (row, count), blob in zip(batch, blobs, strict=True):
            expected = count * itemsize
            if len(blob) != expected:
                msg = f"Short read from {segy_file.url}: expected {expected} bytes, got {len(blob)}."
                raise OSError(msg)
            raw_traces = np.frombuffer(blob, dtype=np.uint8).reshape(count, itemsize)
            header_bytes[row : row + count] = raw_traces[:, header_offset : header_offset + header_itemsize]
        del blobs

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
    ``fs.cat_ranges`` (which executes batches concurrently on async cloud filesystems).
    When the decoded dtype keeps the same itemsize as the raw SEG-Y trace dtype, decoding
    happens in place; widening transforms fall back to a dedicated output buffer.

    Args:
        segy_file: Open SEG-Y file.
        trace_indexes: Trace indexes to fetch, in any order.
        keep_raw_headers: Also return the undecoded header bytes.

    Returns:
        ``(order, traces, raw_headers)``. Row ``i`` of ``traces`` and ``raw_headers`` is trace
        ``trace_indexes[order[i]]``. ``raw_headers`` is None unless requested.

    Raises:
        IndexError: If any trace index is negative or outside ``[0, segy_file.num_traces)``.
        OSError: If a range read returns fewer or more bytes than requested.
    """
    order = np.argsort(trace_indexes, kind="stable")
    sorted_traces = trace_indexes[order].astype(np.int64, copy=False)
    trace_dtype = segy_file.spec.trace.dtype
    trace_offset = int(segy_file.spec.trace.offset)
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
    runs = plan_trace_runs(sorted_traces, FETCH_REQUEST_BYTES // itemsize)

    decoded_dtype: np.dtype[Any] = trace_dtype
    out_traces: np.ndarray | None = None

    for batch in _iter_run_batches(runs, itemsize):
        starts = [trace_offset + int(sorted_traces[row]) * itemsize for row, _ in batch]
        ends = [start + count * itemsize for start, (_, count) in zip(starts, batch, strict=True)]
        blobs = _read_ranges(segy_file, starts, ends)
        for (row, count), blob in zip(batch, blobs, strict=True):
            expected = count * itemsize
            if len(blob) != expected:
                msg = f"Short read from {segy_file.url}: expected {expected} bytes, got {len(blob)}."
                raise OSError(msg)
            rows = slice(row, row + count)
            # Copy through a byte view: structured assignment skips unnamed header bytes, so raw
            # headers would otherwise carry uninitialized padding.
            trace_bytes[row * itemsize : (row + count) * itemsize] = np.frombuffer(blob, dtype=np.uint8)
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
        del blobs

    result = out_traces if out_traces is not None else traces.view(decoded_dtype)
    return order, result, raw_headers
