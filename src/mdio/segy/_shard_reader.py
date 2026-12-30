"""Concurrent index reads and one-block prefetch for a spatial column of Zarr shards."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from typing import TYPE_CHECKING

from mdio.segy._async import READ_CONCURRENCY
from mdio.segy._async import bounded_reads
from mdio.segy._obstore import get_obstore
from mdio.segy._obstore import get_obstore_loop

if TYPE_CHECKING:
    from collections.abc import Generator
    from concurrent.futures import Future

    import numpy as np
    from numpy.typing import NDArray

    from mdio.segy._shard_layout import ShardCodecSpec
    from mdio.segy._shard_layout import ShardLayout

type EncodedBlock = list[tuple[int, memoryview]]
type BlockSlices = tuple[slice, ...]

DEFAULT_INDEX_CACHE_BYTES = 32 * 1024**2
DEFAULT_INDEX_CACHE_INDICES = 16_384

type _IndexList = list[NDArray[np.uint64] | None]


class ShardIndexCache:
    """Bounded per-export LRU cache of decoded shard indices owned by the obstore event loop."""

    __slots__ = ("_current_bytes", "_current_indices", "_entries", "_max_bytes", "_max_indices")

    def __init__(
        self,
        max_bytes: int = DEFAULT_INDEX_CACHE_BYTES,
        *,
        max_indices: int = DEFAULT_INDEX_CACHE_INDICES,
    ) -> None:
        self._max_bytes = max_bytes
        self._max_indices = max(1, max_indices)
        self._current_bytes = 0
        self._current_indices = 0
        self._entries: OrderedDict[tuple[str, ...], tuple[int, int, asyncio.Task[_IndexList] | _IndexList]] = (
            OrderedDict()
        )

    @property
    def max_bytes(self) -> int:
        """Maximum total decoded index bytes retained in the cache."""
        return self._max_bytes

    def _evict_key(self, key: tuple[str, ...], expected: object) -> None:
        current = self._entries.get(key)
        if current is not None and current[2] is expected:
            del self._entries[key]
            self._current_bytes -= current[0]
            self._current_indices -= current[1]

    async def get_column_indices(
        self,
        layout: ShardLayout,
        paths: list[str],
    ) -> _IndexList:
        """Fetch or reuse decoded trailing indices for one spatial column of time shards."""
        count = len(paths)
        weight = count * layout.spec.raw_index_bytes
        if weight <= 0 or weight > self._max_bytes or count > self._max_indices:
            return await _column_indices(layout, paths)

        key = tuple(paths)
        entry = self._entries.get(key)
        if entry is not None:
            cached = entry[2]
            if isinstance(cached, asyncio.Task):
                if cached.done() and (cached.cancelled() or cached.exception() is not None):
                    self._evict_key(key, cached)
                else:
                    self._entries.move_to_end(key)
                    return await cached
            else:
                self._entries.move_to_end(key)
                return cached

        while self._entries and (
            self._current_bytes + weight > self._max_bytes or self._current_indices + count > self._max_indices
        ):
            _, (evicted_weight, evicted_count, _) = self._entries.popitem(last=False)
            self._current_bytes -= evicted_weight
            self._current_indices -= evicted_count

        task = asyncio.create_task(_column_indices(layout, paths))
        self._entries[key] = (weight, count, task)
        self._current_bytes += weight
        self._current_indices += count

        def _finalize(done_task: asyncio.Task[_IndexList]) -> None:
            current = self._entries.get(key)
            if current is None or current[2] is not done_task:
                return
            if done_task.cancelled() or done_task.exception() is not None:
                self._evict_key(key, done_task)
            else:
                self._entries[key] = (weight, count, done_task.result())

        task.add_done_callback(_finalize)
        return await task


def column_index_bytes(spec: ShardCodecSpec, n_samples: int) -> int:
    """Budget all decoded indices plus the active batch of encoded index reads."""
    count = spec.num_time_shards(n_samples)
    return count * spec.raw_index_bytes + min(count, READ_CONCURRENCY) * spec.expected_index_size


async def _read_index(layout: ShardLayout, path: str) -> NDArray[np.uint64] | None:
    """Fetch the trailing index. Strict missing-shard reads are delegated to Zarr at planning."""
    obstore = get_obstore()
    try:
        response = await obstore.get_async(
            layout.object_store, path, options={"range": {"suffix": layout.spec.expected_index_size}}
        )
        raw = await response.bytes_async()
    except (FileNotFoundError, obstore.exceptions.NotFoundError):
        return None
    return layout.decode_index(memoryview(raw))


async def _column_indices(layout: ShardLayout, paths: list[str]) -> list[NDArray[np.uint64] | None]:
    return await bounded_reads(_read_index(layout, path) for path in paths)


async def _read_ranges(
    layout: ShardLayout,
    path: str,
    entries: NDArray[np.uint64],
    first_sample: int,
    n_samples: int,
) -> EncodedBlock:
    """Pair compressed buffers with their absolute sample starts, skipping elided chunks."""
    samples, starts, ends = layout.live_chunk_ranges(entries, first_sample, n_samples)
    if not starts:
        return []
    buffers = await get_obstore().get_ranges_async(layout.object_store, path, starts=starts, ends=ends)
    return [(sample, memoryview(buf)) for sample, buf in zip(samples, buffers, strict=True)]


async def _read_block(
    layout: ShardLayout,
    paths: list[str],
    indices: list[NDArray[np.uint64] | None],
    block: BlockSlices,
    n_samples: int,
) -> EncodedBlock:
    local = tuple(s.start // c for s, c in zip(block, layout.spec.chunk_shape[:-1], strict=True))
    reads = (
        _read_ranges(layout, paths[i], index[local], i * layout.spec.shard_shape[-1], n_samples)
        for i, index in enumerate(indices)
        if index is not None
    )
    return [chunk for shard in await bounded_reads(reads) for chunk in shard]


def iter_shard_blocks(
    layout: ShardLayout,
    shard_spatial: tuple[int, ...],
    blocks: list[BlockSlices],
    n_samples: int,
    *,
    index_cache: ShardIndexCache | None = None,
) -> Generator[tuple[BlockSlices, EncodedBlock]]:
    """Fetch the next live block while the caller decodes and writes the current one."""
    if not blocks:
        return
    loop = get_obstore_loop()
    paths = layout.column_paths(shard_spatial, n_samples)
    coro = index_cache.get_column_indices(layout, paths) if index_cache is not None else _column_indices(layout, paths)
    indices = asyncio.run_coroutine_threadsafe(coro, loop).result()

    def submit(block: BlockSlices) -> Future[EncodedBlock]:
        return asyncio.run_coroutine_threadsafe(_read_block(layout, paths, indices, block, n_samples), loop)

    pending = submit(blocks[0])
    try:
        for i, block in enumerate(blocks):
            fetched = pending.result()
            if i + 1 < len(blocks):
                pending = submit(blocks[i + 1])
            yield block, fetched
    finally:
        pending.cancel()
