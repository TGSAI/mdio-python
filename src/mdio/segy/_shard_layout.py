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

from mdio.segy._obstore import OBSTORE_ERRORS
from mdio.segy._obstore import require_obstore
from mdio.segy._obstore import resolve_obstore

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


def _validate_array_layout(
    data_array: zarr_Array[Any],
    *,
    read_only: bool,
) -> tuple[ArrayV3Metadata, ShardingCodec] | None:
    """Validate Zarr v3 metadata, array config, and sharding codec for direct shard I/O."""
    fallback_op = "reads" if read_only else "writes"
    if not _ZARR_INTERNALS_AVAILABLE:
        logger.warning(
            "Zarr v3 shard-assembly internals unavailable; falling back to standard Zarr %s.",
            fallback_op,
        )
        return None

    if read_only and getattr(data_array.config, "read_missing_chunks", True) is False:
        logger.warning(
            "Sharded array %r disables read_missing_chunks; falling back to standard Zarr %s.",
            data_array.name,
            fallback_op,
        )
        return None

    metadata = data_array.metadata
    if (
        not isinstance(metadata, ArrayV3Metadata)
        or len(metadata.codecs) != 1
        or metadata.storage_transformers
        or data_array.config.order != "C"
    ):
        logger.warning(
            "Sharded array %r uses unsupported metadata/layout (codecs=%d, storage_transformers=%s, order=%s); "
            "falling back to standard Zarr %s.",
            data_array.name,
            len(metadata.codecs) if isinstance(metadata, ArrayV3Metadata) else 0,
            bool(getattr(metadata, "storage_transformers", None)),
            data_array.config.order,
            fallback_op,
        )
        return None

    codec = metadata.codecs[0]
    if not isinstance(codec, ShardingCodec) or codec.index_location != "end":
        logger.warning(
            "Sharded array %r uses non-trailing index or custom codec pipeline; falling back to standard Zarr %s.",
            data_array.name,
            fallback_op,
        )
        return None

    return metadata, codec


@dataclass(frozen=True, slots=True)
class ShardLayout:
    """Validated Zarr v3 sharding layout, evolved sync codecs, and ``obstore`` handle.

    Use :meth:`from_array` to check eligibility and build a reusable layout in one step.
    """

    chunk_shape: tuple[int, ...]
    shard_shape: tuple[int, ...]
    chunks_per_shard: tuple[int, ...]
    dtype: np.dtype[np.generic]
    fill_value: Any
    object_store: ObjectStore
    key_prefix: str
    metadata: ArrayV3Metadata
    chunk_spec: ArraySpec
    index_spec: ArraySpec
    inner_transform: ChunkTransform
    index_transform: ChunkTransform
    expected_index_size: int

    @classmethod
    def from_array(cls, data_array: zarr_Array[Any], *, read_only: bool = False) -> ShardLayout | None:
        """Build a :class:`ShardLayout` when ``data_array`` supports direct streaming shard I/O.

        Inspects metadata and evolves Zarr v3 inner/index codecs without performing any store I/O.
        Returns ``None`` on unsharded arrays or unsupported codec/layout configurations.

        Args:
            data_array: Target Zarr array.
            read_only: When True, avoid creating local directories when resolving ``LocalStore``
                and decline layouts with ``read_missing_chunks=False``.

        Returns:
            A :class:`ShardLayout` when direct streaming shard I/O applies, otherwise ``None``.
        """
        if data_array.shards is None or data_array.ndim < _MIN_SHARD_NDIM:
            return None
        require_obstore()

        validated = _validate_array_layout(data_array, read_only=read_only)
        if validated is None:
            return None
        metadata, codec = validated

        try:
            chunk_shape = tuple(codec.chunk_shape)
            shard_shape = tuple(data_array.shards)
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
            logger.warning(
                "Direct shard assembly unavailable (%s); falling back to standard Zarr %s.",
                exc,
                "reads" if read_only else "writes",
            )
            return None

        object_store, key_prefix = resolve_obstore(data_array.store_path, mkdir=not read_only)
        return cls(
            chunk_shape=chunk_shape,
            shard_shape=shard_shape,
            chunks_per_shard=chunks_per_shard,
            dtype=data_array.dtype,
            fill_value=data_array.fill_value,
            object_store=object_store,
            key_prefix=key_prefix,
            metadata=metadata,
            chunk_spec=chunk_spec,
            index_spec=index_spec,
            inner_transform=inner_transform,
            index_transform=index_transform,
            expected_index_size=expected_index_size,
        )

    @classmethod
    def try_from_array(cls, data_array: zarr_Array[Any], *, read_only: bool = False) -> ShardLayout | None:
        """Like :meth:`from_array`, but logs a warning and returns ``None`` on store/config errors."""
        try:
            return cls.from_array(data_array, read_only=read_only)
        except OBSTORE_ERRORS as exc:
            logger.warning(
                "Could not initialize obstore for sharded array %r (%s); falling back to standard fsspec path.",
                data_array.name,
                exc,
            )
            return None

    def column_paths(self, shard_spatial: tuple[int, ...], n_samples: int) -> list[str]:
        """Return object-store keys for all time shards in one spatial shard column."""
        n_time_shards = -(-n_samples // self.shard_shape[-1])
        prefix = self.key_prefix
        return [
            f"{prefix}/{chunk_key}" if prefix else chunk_key
            for chunk_key in (self.metadata.encode_chunk_key((*shard_spatial, t)) for t in range(n_time_shards))
        ]

    def encode_chunk(self, chunk: NDArray[Any]) -> NDArray[Any] | None:
        """Encode one inner chunk, returning ``None`` when elided as empty."""
        encoded = encode_or_elide_chunk(
            self.chunk_spec.prototype.nd_buffer.from_numpy_array(chunk),
            self.chunk_spec,
            self.inner_transform.encode_chunk,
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
        index_nd = self.index_spec.prototype.nd_buffer.from_numpy_array(offsets_and_lengths)
        index_bytes = self.index_transform.encode_chunk(index_nd, self.index_spec)
        if index_bytes is None or len(index_bytes) != self.expected_index_size:
            msg = "Encoded shard index size differs from the size readers expect."
            raise RuntimeError(msg)
        return bytes(index_bytes.as_numpy_array())

    def decode_index(self, raw: bytes | bytearray | memoryview) -> NDArray[np.uint64]:
        """Decode raw trailing shard index bytes into an ``(*chunks_per_shard, 2)`` array."""
        buf = self.index_spec.prototype.buffer.from_bytes(raw)
        return self.index_transform.decode_chunk(buf, self.index_spec).as_numpy_array()

    def decode_chunk(self, raw: bytes | bytearray | memoryview) -> NDArray[Any]:
        """Decode one compressed inner chunk from raw shard bytes."""
        buf = self.chunk_spec.prototype.buffer.from_bytes(raw)
        return self.inner_transform.decode_chunk(buf, self.chunk_spec).as_numpy_array()
