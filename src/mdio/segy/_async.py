"""Event loop lifetime for synchronous SEG-Y workers calling async storage clients."""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import threading

logger = logging.getLogger(__name__)


def start_async_loop(name: str) -> asyncio.AbstractEventLoop:
    """Start a dedicated storage loop and stop its daemon thread at process exit."""
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def run() -> None:
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)
        loop.run_forever()

    thread = threading.Thread(target=run, name=f"mdio-{name}-{os.getpid()}", daemon=True)
    thread.start()
    ready.wait()

    @atexit.register
    def stop() -> None:
        if loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        if thread.is_alive():
            logger.warning("Event loop thread %s did not terminate within 5 seconds.", thread.name)

    return loop
