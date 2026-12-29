"""Bounded whole-object prefetch for a spatial column of unsharded Zarr v3 chunks."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from typing import TYPE_CHECKING

from mdio.segy._async import READ_CONCURRENCY
from mdio.segy._obstore import get_obstore
from mdio.segy._obstore import get_obstore_loop

if TYPE_CHECKING:
    from collections.abc import Generator
    from concurrent.futures import Future

    from mdio.segy._shard_layout import ChunkLayout

# Estimate encoded size at the padded, uncompressed chunk size, as in the worker budget.
CHUNK_READ_BUFFER_BYTES = 64 * 1024 * 1024


def _read_window(chunk_bytes: int, num_chunks: int) -> int:
    """Limit outstanding objects by both concurrency and bytes, allowing one oversized chunk."""
    return min(num_chunks, READ_CONCURRENCY, max(1, CHUNK_READ_BUFFER_BYTES // chunk_bytes))


def chunk_read_buffer_bytes(chunk_bytes: int, num_chunks: int) -> int:
    """Estimate peak encoded pipeline bytes for reading one unsharded chunk column.

    Args:
        chunk_bytes: Estimated byte size of one chunk (typically uncompressed size).
        num_chunks: Number of depth chunks covering the column along the sample axis.

    Returns:
        Estimated peak encoded bytes held across the active concurrency and byte window.
    """
    return _read_window(chunk_bytes, num_chunks) * chunk_bytes


async def _read_chunk(layout: ChunkLayout, path: str) -> memoryview | None:
    """Fetch one whole chunk object, returning ``None`` only when missing."""
    obstore = get_obstore()
    try:
        response = await obstore.get_async(layout.object_store, path)
        raw = await response.bytes_async()
    except (FileNotFoundError, obstore.exceptions.NotFoundError):
        return None
    return memoryview(raw)


def iter_chunk_column(
    layout: ChunkLayout,
    spatial: tuple[int, ...],
    n_samples: int,
) -> Generator[tuple[int, memoryview]]:
    """Stream existing chunks along one spatial column while overlapping prefetch with decode.

    Missing chunks are skipped so the caller can leave fill values in place. Any other storage
    error propagates after cancelling remaining in-flight reads.

    Args:
        layout: Worker-local unsharded array and store.
        spatial: Spatial chunk index tuple identifying the column.
        n_samples: Total number of samples along the trailing axis.

    Yields:
        Absolute sample offset and encoded payload of each existing chunk in depth order.
    """
    chunk_depth = layout.spec.chunk_shape[-1]
    chunk_bytes = math.prod(layout.spec.chunk_shape) * layout.spec.dtype.itemsize
    num_chunks = -(-n_samples // chunk_depth)
    window = _read_window(chunk_bytes, num_chunks)
    loop = get_obstore_loop()
    pending: deque[Future[memoryview | None]] = deque()

    def submit(depth: int) -> None:
        path = layout.chunk_path(spatial, depth)
        pending.append(asyncio.run_coroutine_threadsafe(_read_chunk(layout, path), loop))

    try:
        for depth in range(window):
            submit(depth)
        for depth in range(num_chunks):
            payload = pending.popleft().result()
            if payload is not None:
                yield depth * chunk_depth, payload
                del payload
            if depth + window < num_chunks:
                submit(depth + window)
    finally:
        for fut in pending:
            fut.cancel()
