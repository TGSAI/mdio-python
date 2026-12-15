"""Lifetime and error handling for asynchronous SEG-Y I/O."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from mdio.segy._async import READ_CONCURRENCY
from mdio.segy._async import bounded_reads
from mdio.segy._async import storage_loop

if TYPE_CHECKING:
    from collections.abc import Iterator


def test_storage_loops_reused_per_backend() -> None:
    """Sequential conversions share a running SEG-Y loop distinct from the obstore loop."""
    loop = storage_loop("segy")
    assert loop.is_running()
    assert storage_loop("segy") is loop
    assert storage_loop("obstore") is not loop


def test_failed_read_drains_siblings_and_skips_queued_work() -> None:
    """An error cannot leave later reads running on the persistent loop."""
    started: set[int] = set()
    settled: set[int] = set()

    async def read(i: int) -> None:
        started.add(i)
        try:
            if i == READ_CONCURRENCY - 1:
                msg = "read failed"
                raise OSError(msg)
            await asyncio.Event().wait()
        finally:
            settled.add(i)

    async def run() -> None:
        with pytest.raises(OSError, match="read failed"):
            await bounded_reads(read(i) for i in range(2 * READ_CONCURRENCY))
        assert started == settled == set(range(READ_CONCURRENCY))

    asyncio.run(run())


def test_request_creation_failure_cancels_partial_batch() -> None:
    """A synchronous client error must also settle already submitted reads."""

    async def run() -> None:
        first = asyncio.get_running_loop().create_future()

        def reads() -> Iterator[asyncio.Future[None]]:
            yield first
            msg = "request construction failed"
            raise ValueError(msg)

        with pytest.raises(ValueError, match="request construction failed"):
            await bounded_reads(reads())
        assert first.cancelled()

    asyncio.run(run())
