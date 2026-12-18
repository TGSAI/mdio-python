"""Zarr v3 sharding layout inspection, sync codec transforms, and ``obstore`` store resolution.

Isolates all private Zarr v3 codec/chunk-utils internals so both streaming shard ingestion
(:mod:`mdio.segy._shard_writer`) and streaming shard export (:mod:`mdio.segy._shard_exporter`)
share one guarded compatibility boundary.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from zarr.storage import LocalStore as ZarrLocalStore
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.segy._obstore import get_obstore
from mdio.segy._obstore import require_obstore

# Zarr v3 does not yet expose a public streaming shard-assembly API; guard internal imports so an
# incompatible future Zarr release cleanly disables direct shard I/O without breaking imports.
try:
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.array_spec import ArrayConfig
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.chunk_utils import ChunkTransform
    from zarr.core.chunk_utils import encode_or_elide_chunk
    from zarr.core.chunk_utils import evolve_codecs
    from zarr.core.dtype import UInt64
    from zarr.core.metadata import ArrayV3Metadata

    _ZARR_INTERNALS_AVAILABLE = True
except ImportError:
    _ZARR_INTERNALS_AVAILABLE = False

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from obstore.store import ObjectStore
    from zarr import Array as zarr_Array

logger = logging.getLogger(__name__)

# Zarr v3 sharding_indexed sentinel for an absent inner chunk (offset = length = 2^64 - 1).
_EMPTY_CHUNK_SENTINEL = np.uint64(np.iinfo(np.uint64).max)
# Direct sharded I/O tiles at least one spatial axis plus the trailing vertical/sample axis.
_MIN_SHARD_NDIM = 2


class IneligibleShardLayoutError(RuntimeError):
    """An array or its backing store cannot support direct shard I/O."""


@dataclass(frozen=True, slots=True)
class ShardGeometry:
    """Picklable array contract for the task offsets and memory budget computed by the parent."""

    shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    shard_shape: tuple[int, ...]
    dtype: np.dtype[np.generic]


@dataclass(frozen=True, slots=True)
class ShardCodecSpec:
    """Zarr v3 codecs and storage for a validated sharded array."""

    store: ZarrLocalStore | ZarrObjectStore[Any]
    chunk_shape: tuple[int, ...]
    shard_shape: tuple[int, ...]
    chunks_per_shard: tuple[int, ...]
    dtype: np.dtype[np.generic]
    fill_value: Any
    metadata: ArrayV3Metadata
    chunk_spec: ArraySpec
    index_spec: ArraySpec
    inner_transform: ChunkTransform
    index_transform: ChunkTransform
    expected_index_size: int

    @classmethod
    def from_array(cls, data_array: zarr_Array[Any], *, read_only: bool = False) -> ShardCodecSpec | None:
        """Check direct I/O eligibility without creating a client or local directories."""
        try:
            return _build_codec_spec(data_array, read_only=read_only)
        except IneligibleShardLayoutError as exc:
            if data_array.shards is not None and data_array.ndim >= _MIN_SHARD_NDIM:
                logger.warning("%s; falling back to standard Zarr %s.", exc, "reads" if read_only else "writes")
            return None

    @property
    def geometry(self) -> ShardGeometry:
        """Return only the planning fields, excluding process-local codecs and storage handles."""
        return ShardGeometry(self.metadata.shape, self.chunk_shape, self.shard_shape, self.dtype)

    @property
    def raw_index_bytes(self) -> int:
        """Return the decoded size in bytes of one ``(*chunks_per_shard, 2)`` uint64 index table."""
        return 16 * math.prod(self.chunks_per_shard)

    def num_time_shards(self, n_samples: int) -> int:
        """Return the number of shards covering ``n_samples`` along the trailing sample axis."""
        return -(-n_samples // self.shard_shape[-1])


def _validate_array_layout(
    data_array: zarr_Array[Any],
    *,
    read_only: bool,
) -> tuple[ArrayV3Metadata, ShardingCodec]:
    """Validate Zarr v3 metadata, array config, and sharding codec for direct shard I/O."""
    if not _ZARR_INTERNALS_AVAILABLE:
        msg = f"Zarr v3 shard-assembly internals unavailable for {data_array.name!r}"
        raise IneligibleShardLayoutError(msg)

    if read_only and getattr(data_array.config, "read_missing_chunks", True) is False:
        msg = f"Sharded array {data_array.name!r} disables read_missing_chunks"
        raise IneligibleShardLayoutError(msg)

    metadata = data_array.metadata
    if not isinstance(metadata, ArrayV3Metadata):
        msg = f"Array {data_array.name!r} does not use Zarr v3 metadata"
        raise IneligibleShardLayoutError(msg)
    if len(metadata.codecs) != 1 or metadata.storage_transformers or data_array.config.order != "C":
        msg = (
            f"Sharded array {data_array.name!r} uses unsupported metadata/layout (codecs={len(metadata.codecs)}, "
            f"storage_transformers={bool(metadata.storage_transformers)}, order={data_array.config.order})"
        )
        raise IneligibleShardLayoutError(msg)

    codec = metadata.codecs[0]
    if not isinstance(codec, ShardingCodec):
        msg = f"Array {data_array.name!r} uses {type(codec).__name__} instead of ShardingCodec"
        raise IneligibleShardLayoutError(msg)
    if codec.index_location != "end":
        msg = f"Sharded array {data_array.name!r} uses a non-trailing index"
        raise IneligibleShardLayoutError(msg)

    return metadata, codec


def _build_codec_spec(data_array: zarr_Array[Any], *, read_only: bool) -> ShardCodecSpec:
    """Validate metadata and evolve inner/index codecs purely in memory (no store I/O)."""
    shard_shape = data_array.shards
    if shard_shape is None:
        msg = f"Array {data_array.name!r} is unsharded"
        raise IneligibleShardLayoutError(msg)
    if data_array.ndim < _MIN_SHARD_NDIM:
        msg = f"Array {data_array.name!r} needs at least {_MIN_SHARD_NDIM} dimensions for direct shard I/O"
        raise IneligibleShardLayoutError(msg)
    require_obstore()
    store = data_array.store
    if not isinstance(store, (ZarrLocalStore, ZarrObjectStore)):
        msg = f"Array {data_array.name!r} requires an obstore-compatible Zarr store, got {type(store).__name__}"
        raise IneligibleShardLayoutError(msg)

    metadata, codec = _validate_array_layout(data_array, read_only=read_only)
    try:
        chunk_shape = tuple(codec.chunk_shape)
        chunks_per_shard = tuple(s // c for s, c in zip(shard_shape, chunk_shape, strict=True))
        prototype = default_buffer_prototype()
        chunk_spec = ArraySpec(
            shape=chunk_shape,
            dtype=metadata.dtype,
            fill_value=metadata.fill_value,
            config=data_array.config,
            prototype=prototype,
        )
        index_spec = ArraySpec(
            shape=(*chunks_per_shard, 2),
            dtype=UInt64(endianness="little"),
            fill_value=_EMPTY_CHUNK_SENTINEL,
            config=ArrayConfig(order="C", write_empty_chunks=False),
            prototype=prototype,
        )
        inner_transform = ChunkTransform(codecs=evolve_codecs(codec.codecs, chunk_spec))
        index_transform = ChunkTransform(codecs=evolve_codecs(codec.index_codecs, index_spec))
        expected_index_size = index_transform.compute_encoded_size(16 * math.prod(chunks_per_shard), index_spec)
    except (TypeError, AttributeError, NotImplementedError) as exc:
        msg = f"Direct shard assembly unavailable for {data_array.name!r} ({exc})"
        raise IneligibleShardLayoutError(msg) from exc

    if not isinstance(expected_index_size, int) or expected_index_size <= 0:
        msg = f"Sharded array {data_array.name!r} has non-fixed or invalid shard index size ({expected_index_size!r})"
        raise IneligibleShardLayoutError(msg)

    return ShardCodecSpec(
        store=store,
        chunk_shape=chunk_shape,
        shard_shape=shard_shape,
        chunks_per_shard=chunks_per_shard,
        dtype=data_array.dtype,
        fill_value=data_array.fill_value,
        metadata=metadata,
        chunk_spec=chunk_spec,
        index_spec=index_spec,
        inner_transform=inner_transform,
        index_transform=index_transform,
        expected_index_size=expected_index_size,
    )


@dataclass(frozen=True, slots=True)
class ShardLayout:
    """Worker-local binding of a validated sharding specification to an open store."""

    spec: ShardCodecSpec
    object_store: ObjectStore
    key_prefix: str

    @classmethod
    def open(
        cls,
        data_array: zarr_Array[Any],
        expected: ShardGeometry,
        *,
        read_only: bool = False,
    ) -> ShardLayout:
        """Validate the worker's array and planned geometry before opening its store."""
        spec = _build_codec_spec(data_array, read_only=read_only)
        if spec.geometry != expected:
            msg = f"Shard layout changed for {data_array.name!r}: expected {expected}, got {spec.geometry}."
            raise RuntimeError(msg)
        if isinstance(spec.store, ZarrLocalStore):
            store = get_obstore().store.LocalStore(prefix=spec.store.root, mkdir=not read_only)
        else:
            store = spec.store.store
        return cls(spec, store, data_array.store_path.path.strip("/"))

    def new_index_table(self) -> NDArray[np.uint64]:
        """Allocate an empty ``(*chunks_per_shard, 2)`` little-endian uint64 shard index table."""
        return np.full((*self.spec.chunks_per_shard, 2), _EMPTY_CHUNK_SENTINEL, dtype="<u8", order="C")

    def live_chunk_ranges(
        self,
        entries: NDArray[np.uint64],
        first_sample: int,
        n_samples: int,
    ) -> tuple[list[int], list[int], list[int]]:
        """Extract ``(sample_starts, byte_starts, byte_ends)`` for non-empty chunks in one column."""
        samples: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        for depth, (offset, size) in enumerate(entries):
            sample = first_sample + depth * self.spec.chunk_shape[-1]
            if sample >= n_samples:
                break
            if offset != _EMPTY_CHUNK_SENTINEL and size:
                samples.append(sample)
                starts.append(int(offset))
                ends.append(int(offset) + int(size))
        return samples, starts, ends

    def column_paths(self, shard_spatial: tuple[int, ...], n_samples: int) -> list[str]:
        """Return object-store keys for all time shards in one spatial shard column."""
        n_time_shards = self.spec.num_time_shards(n_samples)
        keys = (self.spec.metadata.encode_chunk_key((*shard_spatial, t)) for t in range(n_time_shards))
        return [f"{self.key_prefix}/{key}" for key in keys] if self.key_prefix else list(keys)

    def encode_chunk(self, chunk: NDArray[Any]) -> NDArray[Any] | None:
        """Encode one inner chunk, returning ``None`` when elided as empty."""
        encoded = encode_or_elide_chunk(
            self.spec.chunk_spec.prototype.nd_buffer.from_numpy_array(chunk),
            self.spec.chunk_spec,
            self.spec.inner_transform.encode_chunk,
        )
        return None if encoded is None else encoded.as_numpy_array()

    def encode_index(self, offsets_and_lengths: NDArray[np.uint64]) -> bytes:
        """Encode an ``(*chunks_per_shard, 2)`` shard index into raw trailing index bytes.

        Args:
            offsets_and_lengths: Array of ``(offset, nbytes)`` pairs for each inner chunk.

        Returns:
            Encoded trailing shard index bytes.

        Raises:
            RuntimeError: If the encoded index size differs from ``expected_index_size``.
        """
        index_nd = self.spec.index_spec.prototype.nd_buffer.from_numpy_array(offsets_and_lengths)
        index_bytes = self.spec.index_transform.encode_chunk(index_nd, self.spec.index_spec)
        if index_bytes is None or len(index_bytes) != self.spec.expected_index_size:
            msg = "Encoded shard index size differs from the size readers expect."
            raise RuntimeError(msg)
        return bytes(index_bytes.as_numpy_array())

    def decode_index(self, raw: bytes | bytearray | memoryview) -> NDArray[np.uint64]:
        """Decode raw trailing shard index bytes into an ``(*chunks_per_shard, 2)`` array."""
        buf = self.spec.index_spec.prototype.buffer.from_bytes(raw)
        return self.spec.index_transform.decode_chunk(buf, self.spec.index_spec).as_numpy_array()

    def decode_chunk(self, raw: bytes | bytearray | memoryview) -> NDArray[Any]:
        """Decode one compressed inner chunk from raw shard bytes."""
        buf = self.spec.chunk_spec.prototype.buffer.from_bytes(raw)
        return self.spec.inner_transform.decode_chunk(buf, self.spec.chunk_spec).as_numpy_array()
