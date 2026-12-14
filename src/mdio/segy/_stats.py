"""Canonical sample summary statistics for SEG-Y ingestion."""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mdio.builder.schemas.v1.stats import CenteredBinHistogram
from mdio.builder.schemas.v1.stats import SummaryStatistics

if TYPE_CHECKING:
    from collections.abc import Iterable

# `np.ma.masked_values(samples, 0)` masks where `isclose(x, 0, atol=1e-8)`, i.e. |x| <= 1e-8.
_MASKED_ZERO_ATOL = 1e-8
# Walk traces in C-contiguous row slabs so each pass stays hot in CPU cache without allocating
# a full-column masked array copy.
_STATS_SLAB_TRACES = 128


@dataclass(frozen=True, slots=True)
class ChunkStats:
    """Compact per-chunk scalar summary transferred from workers without Pydantic overhead."""

    count: int
    min: float
    max: float
    sum: float
    sum_squares: float


def _exact_sum(values: Iterable[float]) -> float:
    """Exact order-independent float64 sum via Shewchuk summation, returning NaN on inf - inf."""
    try:
        return math.fsum(values)
    except (ValueError, OverflowError):
        return float("nan")


def empty_stats() -> SummaryStatistics:
    """Return a zeroed :class:`SummaryStatistics` instance for datasets with no non-zero samples."""
    return SummaryStatistics(
        count=0,
        min=0,
        max=0,
        sum=0,
        sum_squares=0,
        histogram=CenteredBinHistogram(bin_centers=[], counts=[]),
    )


def summarize_samples(samples: np.ndarray, slab: int = _STATS_SLAB_TRACES) -> ChunkStats | None:
    """Summarize samples, excluding values with ``|x| <= 1e-8`` (matching ``masked_values(..., 0)``).

    ``NaN`` values are retained (not excluded by ``|x| <= 1e-8``) and propagated through min/max/sum
    identically to NumPy's ``np.ma.masked_values(samples, 0)``. Each trace (row along the sample
    axis) is reduced to a float64 sum and sum-of-squares, and trace totals are folded with
    :func:`math.fsum` so results are bit-for-bit invariant to trace ordering and slab size within
    one inner chunk.

    Args:
        samples: Decoded samples shaped ``(n_traces, n_samples)`` (or 1-D, treated as one trace).
        slab: Positive row-axis length of one statistics pass.

    Returns:
        Compact :class:`ChunkStats`, or None when every value is within 1e-8 of zero.
    """
    rows = np.atleast_2d(samples)
    count = 0
    row_sums: list[float] = []
    row_sum_squares: list[float] = []
    min_value: float | None = None
    max_value: float | None = None

    n_rows = int(rows.shape[0])
    is_int = np.issubdtype(rows.dtype, np.integer)
    for offset in range(0, n_rows, slab):
        values = rows[offset : offset + slab]
        # Exact zero test for integers avoids signed-min overflow in `np.abs(INT_MIN)`.
        # For floats, negated `<=` preserves NaN (NaN <= atol is False), matching masked_values.
        keep = values != 0 if is_int else ~(np.abs(values) <= _MASKED_ZERO_ATOL)
        slab_count = int(np.count_nonzero(keep))
        if slab_count == 0:
            continue
        count += slab_count
        kept = values[keep]
        slab_min = float(kept.min())
        slab_max = float(kept.max())
        min_value = slab_min if min_value is None else float(np.minimum(min_value, slab_min))
        max_value = slab_max if max_value is None else float(np.maximum(max_value, slab_max))

        # Reduce per trace (fixed sample-axis order) then fold trace totals with math.fsum so
        # inner-chunk sums are invariant to trace ordering (grid order vs file order) and slab size.
        v64 = np.where(keep, values.astype(np.float64), 0.0)
        row_sums.extend(v64.sum(axis=-1).tolist())
        row_sum_squares.extend(np.square(v64).sum(axis=-1).tolist())

    if min_value is None or max_value is None:
        return None
    return ChunkStats(
        count=count,
        min=min_value,
        max=max_value,
        sum=_exact_sum(row_sums),
        sum_squares=_exact_sum(row_sum_squares),
    )


class StatsAccumulator:
    """Compact streaming accumulator for per-chunk statistics.

    Stores only two C ``double`` arrays (16 bytes per live chunk) instead of retaining Pydantic
    models, then folds totals once via :func:`math.fsum` in :meth:`finalize`. Results are
    bit-for-bit independent of worker completion order for a given inner-chunk layout.
    """

    def __init__(self) -> None:
        self._count = 0
        self._min: float | None = None
        self._max: float | None = None
        self._sums = array("d")
        self._sum_squares = array("d")

    def add(self, partial: ChunkStats) -> None:
        """Fold one non-empty chunk summary into the running accumulator."""
        self._count += partial.count
        self._min = partial.min if self._min is None else float(np.minimum(self._min, partial.min))
        self._max = partial.max if self._max is None else float(np.maximum(self._max, partial.max))
        self._sums.append(partial.sum)
        self._sum_squares.append(partial.sum_squares)

    def finalize(self) -> SummaryStatistics:
        """Produce the final :class:`SummaryStatistics` via :func:`math.fsum`."""
        if self._min is None or self._max is None:
            return empty_stats()
        return SummaryStatistics(
            count=self._count,
            min=self._min,
            max=self._max,
            sum=_exact_sum(self._sums),
            sum_squares=_exact_sum(self._sum_squares),
            histogram=CenteredBinHistogram(bin_centers=[], counts=[]),
        )


def merge_stats(partials: Iterable[ChunkStats]) -> SummaryStatistics:
    """Combine per-chunk summaries using :class:`StatsAccumulator`."""
    acc = StatsAccumulator()
    for partial in partials:
        acc.add(partial)
    return acc.finalize()
