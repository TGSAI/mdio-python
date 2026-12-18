"""Event loop lifetime for synchronous SEG-Y workers calling async storage clients."""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import threading
from concurrent.futures import Future
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from collections.abc import Iterable

logger = logging.getLogger(__name__)
READ_CONCURRENCY = 8
_loops: dict[str, asyncio.AbstractEventLoop] = {}
_lock = threading.Lock()


def _after_fork() -> None:
    # Neither the owning threads nor a thread holding the lock survive fork.
    global _lock  # noqa: PLW0603
    _lock = threading.Lock()
    _loops.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def storage_loop(name: str) -> asyncio.AbstractEventLoop:
    """Reuse one event loop per storage backend and process."""
    with _lock:
        loop = _loops.get(name)
        if loop is None or not loop.is_running():
            _loops[name] = loop = start_async_loop(name)
        return loop


async def bounded_reads[T](reads: Iterable[Awaitable[T]]) -> list[T]:
    """Consume lazy reads in order, draining the active batch before propagating a failure."""
    results: list[T] = []
    remaining = iter(reads)
    while True:
        pending: list[asyncio.Future[T]] = []
        try:
            # A native client can fail synchronously while constructing the next request.
            pending.extend(asyncio.ensure_future(read) for read in islice(remaining, READ_CONCURRENCY))
            if not pending:
                return results
            results.extend(await asyncio.gather(*pending))
        except BaseException:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise


def start_async_loop(name: str) -> asyncio.AbstractEventLoop:
    """Start a dedicated storage loop and stop its daemon thread at process exit."""
    pid = os.getpid()
    ready: Future[asyncio.AbstractEventLoop] = Future()

    def run() -> None:
        # Runner cancels outstanding tasks and closes the loop on its owning thread.
        try:
            with asyncio.Runner() as runner:
                loop = runner.get_loop()
                loop.call_soon(ready.set_result, loop)
                loop.run_forever()
        except BaseException as exc:
            if ready.done():
                raise
            ready.set_exception(exc)

    thread = threading.Thread(target=run, name=f"mdio-{name}-{pid}", daemon=True)
    thread.start()
    loop = ready.result()

    @atexit.register
    def stop() -> None:
        if os.getpid() != pid:
            return
        if loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        if thread.is_alive():
            logger.warning("Event loop thread %s did not terminate within 5 seconds.", thread.name)

    return loop
