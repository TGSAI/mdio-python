"""Byte-bounded SEG-Y reads for header scans and trace ingestion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from segy.arrays import HeaderArray

if TYPE_CHECKING:
    from mdio.segy.file import SegyFileWrapper


# Keep adjacent range requests parallel without joining them into a second full column.
FETCH_REQUEST_BYTES = 8 * 1024**2
FETCH_BATCH_BYTES = 8 * FETCH_REQUEST_BYTES


def _read_runs(segy_file: SegyFileWrapper, indices: np.ndarray, *, headers_only: bool) -> np.ndarray:
    """Read contiguous runs directly into the output without joining their buffers."""
    indexer = segy_file.trace
    dtype = indexer.spec.dtype
    result = np.empty(len(indices), dtype=dtype["header"] if headers_only else dtype)
    target = result.view("V")  # Structured assignment would discard unnamed header bytes.
    step = max(1, min(FETCH_REQUEST_BYTES, FETCH_BATCH_BYTES) // dtype.itemsize)
    batch = step * max(1, FETCH_BATCH_BYTES // (step * dtype.itemsize))
    row = 0
    for first in range(0, len(indices), batch):
        group = indices[first : first + batch]
        starts, ends = indexer.indices_to_byte_ranges(group)
        # Split at gaps and at the request limit, retaining just the endpoints of each run.
        split = np.diff(group) != 1
        split[step - 1 :: step] = True
        bounds = np.r_[0, np.flatnonzero(split) + 1, len(group)]
        for buffer in segy_file.read_range_buffers(
            starts[bounds[:-1]].tolist(), ends[bounds[1:] - 1].tolist(), coalesce_adjacent=False
        ):
            block = np.frombuffer(buffer, dtype=dtype)
            target[row : row + len(block)] = (block["header"] if headers_only else block).view("V")
            row += len(block)
            del block, buffer
    return result


def fetch_trace_headers(segy_file: SegyFileWrapper, trace_range: tuple[int, int]) -> HeaderArray:
    """Stream contiguous trace ranges and decode only trace headers without decoding samples.

    Preserves cloud-native contiguous ~8 MiB range reads while bounding raw resident memory to
    one batch (``FETCH_BATCH_BYTES``) and avoiding full-block concatenation, fancy-index copies,
    and throwaway sample decoding. Raises ``OSError`` via ``SegyFile.read_range_buffers`` on
    short or mismatched reads.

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

    headers = _read_runs(segy_file, np.arange(start_idx, stop_idx, dtype=np.int64), headers_only=True)
    return HeaderArray(segy_file.header.post_process(headers))


def fetch_traces(
    segy_file: SegyFileWrapper,
    trace_indexes: np.ndarray,
    *,
    keep_raw_headers: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fetch traces in file order, letting segy coalesce scattered reads and decode each batch.

    Args:
        segy_file: Open SEG-Y file.
        trace_indexes: Trace indexes to fetch, in any order.
        keep_raw_headers: Also return the undecoded header bytes.

    Returns:
        ``(order, traces, raw_headers)``. Row ``i`` of ``traces`` and ``raw_headers`` is trace
        ``trace_indexes[order[i]]``. ``raw_headers`` is None unless requested.

    Raises:  # noqa: DOC502
        IndexError: If any trace index is negative or outside ``[0, segy_file.num_traces)``.
    """
    order = np.argsort(trace_indexes, kind="stable")
    sorted_traces = trace_indexes[order].astype(np.int64, copy=False)
    trace_dtype = segy_file.spec.trace.dtype
    indexer = segy_file.trace
    raw_headers = (
        np.empty(sorted_traces.size, dtype=np.dtype((np.void, segy_file.spec.trace.header.itemsize)))
        if keep_raw_headers
        else None
    )
    if sorted_traces.size == 0:
        return order, indexer.post_process(np.empty(0, dtype=trace_dtype)), raw_headers
    indexer.normalize_and_validate_query(sorted_traces)

    # Dense and tiled columns benefit from direct copies. For isolated traces, segy's
    # indexer can join the buffers faster than copying them one at a time in Python.
    column = None
    if np.any(np.diff(sorted_traces) == 1):
        column = _read_runs(segy_file, sorted_traces, headers_only=False)

    # Allow for the joined read buffer and two temporary sample arrays during IBM conversion.
    step = max(1, FETCH_BATCH_BYTES // (3 * trace_dtype.itemsize))
    for row in range(0, sorted_traces.size, step):
        rows = slice(row, row + step)
        if column is None:
            # fetch squeezes singleton batches. Preserve unnamed header bytes before in-place decoding.
            raw = np.asarray(indexer.fetch(sorted_traces[rows], raw=True)).reshape(-1).view(trace_dtype)
        else:
            raw = column[rows]
        if raw_headers is not None:
            raw_headers[rows] = raw["header"].view(raw_headers.dtype)
        decoded = indexer.post_process(raw)
        if row == 0:
            if len(decoded) == sorted_traces.size:
                return order, decoded, raw_headers
            if column is not None and decoded.itemsize == column.itemsize:
                traces = column.view(decoded.dtype)
            else:
                traces = np.empty(sorted_traces.size, dtype=decoded.dtype)
        if not np.shares_memory(traces, decoded):
            traces[rows].view("V")[:] = decoded.view("V")
        del raw, decoded
    return order, traces, raw_headers
