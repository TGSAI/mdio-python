"""Concurrent index reads and one-block prefetch for a spatial column of Zarr shards."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mdio.segy._async import READ_CONCURRENCY
from mdio.segy._async import bounded_reads
from mdio.segy._obstore import get_obstore
from mdio.segy._obstore import get_obstore_loop
from mdio.segy._obstore import is_obstore_not_found

if TYPE_CHECKING:
    from collections.abc import Generator
    from concurrent.futures import Future

    import numpy as np
    from numpy.typing import NDArray

    from mdio.segy._shard_layout import ShardCodecSpec
    from mdio.segy._shard_layout import ShardLayout

type EncodedBlock = list[tuple[int, memoryview]]
type BlockSlices = tuple[slice, ...]


def column_index_bytes(spec: ShardCodecSpec, n_samples: int) -> int:
    """Budget all decoded indices plus the active batch of encoded index reads."""
    count = spec.num_time_shards(n_samples)
    return count * spec.raw_index_bytes + min(count, READ_CONCURRENCY) * spec.expected_index_size


async def _read_index(layout: ShardLayout, path: str) -> NDArray[np.uint64] | None:
    """Fetch the trailing index. Strict missing-shard reads are delegated to Zarr at planning."""
    try:
        response = await get_obstore().get_async(
            layout.object_store, path, options={"range": {"suffix": layout.spec.expected_index_size}}
        )
        raw = await response.bytes_async()
    except Exception as exc:
        if is_obstore_not_found(exc):
            return None
        raise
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
) -> Generator[tuple[BlockSlices, EncodedBlock]]:
    """Fetch the next live block while the caller decodes and writes the current one."""
    if not blocks:
        return
    loop = get_obstore_loop()
    paths = layout.column_paths(shard_spatial, n_samples)
    indices = asyncio.run_coroutine_threadsafe(_column_indices(layout, paths), loop).result()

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
