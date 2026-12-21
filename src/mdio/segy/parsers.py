"""Parsers for sections of SEG-Y files."""

from __future__ import annotations

from functools import partial
from math import ceil
from typing import TYPE_CHECKING

import numpy as np
from segy.arrays import HeaderArray

from mdio.core.config import MDIOSettings
from mdio.segy._pool import PoolJob
from mdio.segy._pool import PoolPlan
from mdio.segy._pool import iter_tasks
from mdio.segy._workers import open_scan_file
from mdio.segy._workers import scan_header_block

if TYPE_CHECKING:
    from mdio.segy.file import SegyFileArguments


def parse_headers(
    segy_file_kwargs: SegyFileArguments,
    num_traces: int,
    subset: tuple[str, ...] | None = None,
    block_size: int = 10000,
    progress_bar: bool = True,
) -> HeaderArray:
    """Read packed SEG-Y trace headers in file order.

    Args:
        segy_file_kwargs: SEG-Y file arguments.
        num_traces: Total number of traces in the SEG-Y file.
        subset: Tuple of header names to filter and keep.
        block_size: Number of traces to read for each block.
        progress_bar: Enable or disable progress bar. Default is True.

    Returns:
        One structured header per trace, with IBM32 fields decoded to FLOAT32.

    Raises:
        OSError: If the scan returns a different number of headers than requested.
    """
    if num_traces == 0:
        return scan_header_block(open_scan_file(segy_file_kwargs), (0, 0), subset)

    settings = MDIOSettings()

    n_blocks = ceil(num_traces / block_size)
    trace_ranges = ((start, min(start + block_size, num_traces)) for start in range(0, num_traces, block_size))
    job = PoolJob(segy_file_kwargs, open_scan_file, partial(scan_header_block, subset=subset))
    plan = PoolPlan(
        num_workers=min(n_blocks, settings.import_cpus),
        total=n_blocks,
        unit="block",
        desc="Scanning SEG-Y for geometry attributes",
        ordered=True,
        progress_bar=progress_bar,
    )
    headers = None
    offset = 0
    for block in iter_tasks(job, trace_ranges, plan):
        if headers is None:
            headers = np.empty(num_traces, dtype=block.dtype)
        stop = offset + len(block)
        if stop > num_traces:
            msg = f"SEG-Y scan returned more than {num_traces} headers."
            raise OSError(msg)
        headers[offset:stop] = block
        offset = stop

    if headers is None or offset != num_traces:
        msg = f"SEG-Y scan expected {num_traces} headers, got {offset}."
        raise OSError(msg)
    return HeaderArray(headers)
