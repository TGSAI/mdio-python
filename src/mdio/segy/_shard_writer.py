"""Stream-encode and write Zarr v3 shards straight from SEG-Y inner-chunk trace reads.

A shard spans many inner chunks spatially, and SEG-Y yields whole traces, so writing a shard
through Zarr's standard array API materializes the full uncompressed shard column in memory (and
Zarr copies it again during encoding). Because Zarr v3 ``sharding_indexed`` shards allow inner
chunks in any byte order with a trailing offset/length index, this module encodes each inner chunk
as soon as its traces are read and streams the compressed bytes directly through ``obstore``'s
storage-agnostic :func:`obstore.open_writer_async` interface (S3, GCS, Azure, local, memory).

Each time shard has its own bounded multipart buffer and one bounded pending write.
The trailing index is appended before closing each object.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import wait as futures_wait
from typing import TYPE_CHECKING

import numpy as np

from mdio.segy._obstore import get_obstore
from mdio.segy._obstore import get_obstore_loop
from mdio.segy._obstore import is_obstore_not_found

if TYPE_CHECKING:
    from concurrent.futures import Future
    from types import TracebackType
    from typing import Any
    from typing import Self

    from numpy.typing import NDArray
    from obstore import AsyncWritableFile

    from mdio.segy._shard_layout import ShardLayout

# Buffered part size passed to obstore.open_writer_async (5 MiB satisfies S3's minimum multipart
# part size while keeping per-shard resident memory small across all backends).
SHARD_STREAM_BUFFER_BYTES = 5 * 1024 * 1024
# Concurrent multipart part uploads per open shard writer inside Rust object_store.
SHARD_WRITE_CONCURRENCY = 4
# Python batches need not reach the multipart minimum: obstore buffers them into parts.
SHARD_PAYLOAD_BYTES = 1024**2


async def _write_chunk_async(writer: AsyncWritableFile, payload: bytearray) -> None:
    """Stream a bounded batch of encoded bytes into an open ``obstore`` writer."""
    await writer.write(payload)


async def _close_shard_async(writer: AsyncWritableFile, index_bytes: bytes) -> None:
    """Append the trailing shard index and commit the object atomically."""
    await writer.write(index_bytes)
    await writer.close()


class ShardColumn:
    """Stream-encode a spatial shard column in a newly staged, empty array via ``obstore``.

    Each worker exclusively owns its column. If a close fails, it removes the objects
    submitted for commit after all closes settle. Object stores do not provide a
    transaction across keys.
    """

    @staticmethod
    def stream_buffer_bytes(n_time_shards: int) -> int:
        """Return the streaming multipart and payload buffer footprint for ``n_time_shards`` writers."""
        multipart = n_time_shards * SHARD_STREAM_BUFFER_BYTES * (1 + SHARD_WRITE_CONCURRENCY)
        # One batch under construction, plus a pending batch and its possible native copy per writer.
        payloads = (1 + 2 * n_time_shards) * SHARD_PAYLOAD_BYTES
        return multipart + payloads

    def __init__(
        self,
        layout: ShardLayout,
        spatial_slices: tuple[slice, ...],
        n_samples: int,
    ) -> None:
        shard_spatial_shape = layout.spec.shard_shape[:-1]
        if len(spatial_slices) != len(shard_spatial_shape):
            msg = f"ShardColumn expected {len(shard_spatial_shape)} spatial slices, got {len(spatial_slices)}."
            raise ValueError(msg)
        for axis, (s, d) in enumerate(zip(spatial_slices, shard_spatial_shape, strict=True)):
            if s.start is None or s.start < 0 or s.start % d != 0:
                msg = (
                    f"ShardColumn spatial slice on axis {axis} ({s}) must start at a non-negative "
                    f"multiple of shard extent {d}."
                )
                raise ValueError(msg)
        self._layout = layout
        self._n_samples = n_samples
        self._chunk: NDArray[Any] = np.empty(layout.spec.chunk_shape, dtype=layout.spec.dtype)
        shard_spatial = tuple(s.start // d for s, d in zip(spatial_slices, shard_spatial_shape, strict=True))
        self._paths = layout.column_paths(shard_spatial, n_samples)
        n_time_shards = len(self._paths)
        self._writers: list[AsyncWritableFile | None] = [None] * n_time_shards
        self._offsets: list[int] = [0] * n_time_shards
        self._indices: list[NDArray[np.uint64]] = [layout.new_index_table() for _ in range(n_time_shards)]
        self._in_flight: list[Future[None] | None] = [None] * n_time_shards
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.abort()

    def _wait_slot(self, shard_index: int) -> None:
        """Propagate a failed write before queuing more bytes on this writer."""
        fut = self._in_flight[shard_index]
        if fut is not None:
            try:
                fut.result()
            except BaseException:
                self.abort()
                raise
            self._in_flight[shard_index] = None

    def _submit_payload(self, shard_index: int, payload: bytearray) -> None:
        """Keep at most one pending payload per time shard, in byte order."""
        self._wait_slot(shard_index)
        writer = self._writers[shard_index]
        if writer is None:
            writer = get_obstore().open_writer_async(
                self._layout.object_store,
                self._paths[shard_index],
                buffer_size=SHARD_STREAM_BUFFER_BYTES,
                max_concurrency=SHARD_WRITE_CONCURRENCY,
            )
            self._writers[shard_index] = writer
        self._in_flight[shard_index] = asyncio.run_coroutine_threadsafe(
            _write_chunk_async(writer, payload), get_obstore_loop()
        )

    def _append_chunk(self, shard_index: int, payload: bytearray, encoded: NDArray[Any]) -> bytearray:
        """Submit full batches and return the tail; a single chunk may span several writes."""
        remaining = memoryview(encoded).cast("B")
        while remaining:
            size = min(len(remaining), SHARD_PAYLOAD_BYTES - len(payload))
            payload.extend(remaining[:size])
            remaining = remaining[size:]
            if len(payload) == SHARD_PAYLOAD_BYTES:
                self._submit_payload(shard_index, payload)
                payload = bytearray()
        return payload

    def write(
        self,
        block: tuple[slice, ...],
        live: tuple[NDArray[Any], ...],
        samples: NDArray[Any],
    ) -> None:
        """Encode one inner-chunk spatial column and stream non-empty chunks into each time shard.

        Args:
            block: Spatial slices of the inner chunk within the shard column.
            live: Non-empty trace coordinates within ``block``.
            samples: Decoded trace samples ordered to match ``live``.

        Raises:
            RuntimeError: If called after :meth:`flush` or :meth:`abort`.
        """
        if self._closed:
            msg = "Cannot write to a ShardColumn after flush() or abort()."
            raise RuntimeError(msg)

        layout = self._layout
        spec = layout.spec
        chunk_spatial = spec.chunk_shape[:-1]
        chunk_depth = spec.chunk_shape[-1]
        local = tuple(b.start // c for b, c in zip(block, chunk_spatial, strict=True))
        flat_live = np.ravel_multi_index(live, chunk_spatial)
        chunk_2d = self._chunk.reshape(-1, chunk_depth)

        for shard_index, index_table in enumerate(self._indices):
            payload = bytearray()
            for depth_index in range(spec.chunks_per_shard[-1]):
                start = shard_index * spec.shard_shape[-1] + depth_index * chunk_depth
                if start >= self._n_samples:
                    break
                width = min(chunk_depth, self._n_samples - start)
                self._chunk.fill(spec.fill_value)
                chunk_2d[flat_live, :width] = samples[:, start : start + width]
                encoded = layout.encode_chunk(self._chunk)
                if encoded is None:
                    continue
                offset = self._offsets[shard_index]
                self._offsets[shard_index] = offset + encoded.nbytes
                index_table[(*local, depth_index)] = (offset, encoded.nbytes)
                payload = self._append_chunk(shard_index, payload, encoded)
                del encoded

            if payload:
                self._submit_payload(shard_index, payload)

    def abort(self) -> None:
        """Settle in-flight operations and drop open writers without committing partial shards.

        Note:
            ``obstore``'s ``WritableFile`` does not currently expose an explicit ``abort()`` API.
            Dropping open writers prevents partial shards from becoming visible objects, but on
            S3/GCS any multipart parts already uploaded beyond ``SHARD_STREAM_BUFFER_BYTES`` remain
            incomplete until the bucket's incomplete-multipart-upload lifecycle rule expires them.
        """
        if self._closed:
            return
        self._closed = True
        futures_wait([f for f in self._in_flight if f is not None])
        self._in_flight.clear()
        self._writers.clear()
        self._indices.clear()

    def flush(self) -> None:
        """Append trailing indices to all non-empty time shards and commit them concurrently."""
        if self._closed:
            return
        closing = []
        try:
            # Check every payload and encode every index before committing any object.
            for i in range(len(self._writers)):
                self._wait_slot(i)
            pending = [
                (i, writer, self._layout.encode_index(self._indices[i]))
                for i, writer in enumerate(self._writers)
                if writer is not None
            ]
            loop = get_obstore_loop()
            for i, writer, index_bytes in pending:
                self._in_flight[i] = asyncio.run_coroutine_threadsafe(_close_shard_async(writer, index_bytes), loop)
                closing.append(self._paths[i])
            for i, _, _ in pending:
                self._wait_slot(i)
        except BaseException as exc:
            # A close can fail after publishing. Wait for its siblings before deleting any key.
            self.abort()
            obstore_mod = get_obstore()
            for path in closing:
                try:
                    obstore_mod.delete(self._layout.object_store, path)
                except Exception as cleanup_error:
                    if is_obstore_not_found(cleanup_error):
                        continue
                    exc.add_note(f"Failed to roll back shard {path!r}: {cleanup_error}")
            raise
        finally:
            self.abort()
