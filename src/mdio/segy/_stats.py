"""Canonical sample summary statistics for SEG-Y ingestion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mdio.builder.schemas.v1.stats import CenteredBinHistogram
from mdio.builder.schemas.v1.stats import SummaryStatistics

# `np.ma.masked_values(samples, 0)` masks where `isclose(x, 0, atol=1e-8)`, i.e. |x| <= 1e-8.
_MASKED_ZERO_ATOL = 1e-8
# Walk traces in C-contiguous row slabs so each pass stays hot in CPU cache without allocating
# a full-column masked array copy.
_STATS_SLAB_TRACES = 128
_COMPACT_AT = 1024


@dataclass(frozen=True, slots=True)
class ChunkStats:
    """Per-chunk summary retaining the rounding residuals needed when merging chunks."""

    count: int
    min: float
    max: float
    sum_parts: tuple[float, ...]
    sum_squares_parts: tuple[float, ...]

    @property
    def sum(self) -> float:
        """Return the rounded sample sum for this chunk."""
        return math.fsum(self.sum_parts)

    @property
    def sum_squares(self) -> float:
        """Return the rounded sum of squares for this chunk."""
        return math.fsum(self.sum_squares_parts)


def _sum_parts(values: list[float]) -> tuple[float, ...]:
    """Consume trace totals, preserving any low bits lost when rounding a chunk's sum."""
    parts = []
    # Subtract each rounded total from the original inputs with fsum. For example,
    # [1e20, 1] needs both terms in case another worker contributes -1e20.
    while total := math.fsum(values):
        if not math.isfinite(total):
            msg = "SEG-Y sample statistics exceed the finite float64 range."
            raise OverflowError(msg)
        parts.append(total)
        values.append(-total)
    return tuple(parts)


def empty_stats() -> SummaryStatistics:
    """Return zeroed statistics for datasets with no finite, non-zero samples."""
    return SummaryStatistics(
        count=0,
        min=0,
        max=0,
        sum=0,
        sum_squares=0,
        histogram=CenteredBinHistogram(bin_centers=[], counts=[]),
    )


def summarize_samples(samples: np.ndarray, slab: int = _STATS_SLAB_TRACES) -> ChunkStats | None:
    """Summarize finite samples with ``|x| > 1e-8`` without modifying the input.

    Non-finite values cannot be represented by the numeric fields in ``statsV1`` JSON.
    Each trace is reduced in sample order so the worker's spatial tiling does not affect its totals.

    Args:
        samples: Decoded samples shaped ``(n_traces, n_samples)`` (or 1-D, treated as one trace).
        slab: Positive row-axis length of one statistics pass.

    Returns:
        Compact :class:`ChunkStats`, or None when no samples qualify.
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
        keep = values != 0 if is_int else np.isfinite(values) & (np.abs(values) > _MASKED_ZERO_ATOL)
        slab_count = int(np.count_nonzero(keep))
        if slab_count == 0:
            continue
        count += slab_count
        kept = values[keep]
        slab_min = float(kept.min())
        slab_max = float(kept.max())
        min_value = slab_min if min_value is None else min(min_value, slab_min)
        max_value = slab_max if max_value is None else max(max_value, slab_max)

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
        sum_parts=_sum_parts(row_sums),
        sum_squares_parts=_sum_parts(row_sum_squares),
    )


class StatsAccumulator:
    """Merge trace totals independently of worker completion order and spatial grouping."""

    def __init__(self) -> None:
        self._count = 0
        self._min: float | None = None
        self._max: float | None = None
        self._sums: list[float] = []
        self._sum_squares: list[float] = []

    def add(self, partial: ChunkStats | None) -> None:
        """Merge a chunk or task, retaining only a bounded batch of rounding residuals."""
        if partial is None:
            return
        self._count += partial.count
        self._min = partial.min if self._min is None else min(self._min, partial.min)
        self._max = partial.max if self._max is None else max(self._max, partial.max)
        self._sums.extend(partial.sum_parts)
        self._sum_squares.extend(partial.sum_squares_parts)
        for values in (self._sums, self._sum_squares):
            if len(values) >= _COMPACT_AT:
                values[:] = _sum_parts(values)

    def summary(self) -> ChunkStats | None:
        """Return a compact, mergeable task summary without rounding away low bits."""
        if self._min is None or self._max is None:
            return None
        return ChunkStats(
            count=self._count,
            min=self._min,
            max=self._max,
            sum_parts=_sum_parts(self._sums.copy()),
            sum_squares_parts=_sum_parts(self._sum_squares.copy()),
        )

    def finalize(self) -> SummaryStatistics:
        """Produce the final :class:`SummaryStatistics` via :func:`math.fsum`."""
        if self._min is None or self._max is None:
            return empty_stats()
        return SummaryStatistics(
            count=self._count,
            min=self._min,
            max=self._max,
            sum=math.fsum(self._sums),
            sum_squares=math.fsum(self._sum_squares),
            histogram=CenteredBinHistogram(bin_centers=[], counts=[]),
        )
