"""Event loop lifetime for synchronous SEG-Y workers calling async storage clients."""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import threading
from concurrent.futures import Future

logger = logging.getLogger(__name__)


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
