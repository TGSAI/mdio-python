"""Stream-encode and write Zarr v3 shards straight from SEG-Y inner-chunk trace reads.

A shard spans many inner chunks spatially, and SEG-Y yields whole traces, so writing a shard
through Zarr's standard array API materializes the full uncompressed shard column in memory (and
Zarr copies it again during encoding). Because Zarr v3 ``sharding_indexed`` shards allow inner
chunks in any byte order with a trailing offset/length index, this module encodes each inner chunk
as soon as its traces are read and streams the compressed bytes directly through ``obstore``'s
storage-agnostic :func:`obstore.open_writer_async` interface (S3, GCS, Azure, local, memory).

Each time shard flushes bounded multipart/buffered chunks continuously in Rust as spatial blocks
arrive, keeping worker RSS flat regardless of shard depth and committing the trailing shard index
atomically on close.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from concurrent.futures import Future
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np
from zarr.storage import FsspecStore as ZarrFsspecStore
from zarr.storage import LocalStore as ZarrLocalStore
from zarr.storage import ObjectStore as ZarrObjectStore

try:
    import obstore
    import obstore.store as obstore_store

    _OBSTORE_AVAILABLE = True
except ImportError:
    obstore = None  # type: ignore[assignment]
    obstore_store = None  # type: ignore[assignment]
    _OBSTORE_AVAILABLE = False

# Zarr v3 does not yet expose a public streaming shard-assembly API; guard internal imports so an
# incompatible future Zarr release cleanly disables fast shard assembly without breaking imports.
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
    from zarr.core.sync import _get_loop as zarr_get_loop
    from zarr.registry import get_ndbuffer_class

    _ZARR_INTERNALS_AVAILABLE = True
except ImportError:
    _ZARR_INTERNALS_AVAILABLE = False

if TYPE_CHECKING:
    from types import TracebackType
    from typing import Self

    from obstore import AsyncWritableFile
    from obstore.store import ObjectStore
    from zarr import Array as zarr_Array
    from zarr.core.buffer import Buffer
    from zarr.storage import StorePath

logger = logging.getLogger(__name__)

# Buffered part size passed to obstore.open_writer_async (5 MiB satisfies S3's minimum multipart
# part size while keeping per-shard resident memory small across all backends).
SHARD_STREAM_BUFFER_BYTES = 5 * 1024 * 1024
# Concurrent multipart part uploads per open shard writer inside Rust object_store.
SHARD_WRITE_CONCURRENCY = 4
# Zarr v3 sharding_indexed sentinel for an absent inner chunk (offset = length = 2^64 - 1).
_EMPTY_CHUNK_SENTINEL = np.uint64(np.iinfo(np.uint64).max)
# ShardColumn tiles at least one spatial axis plus the trailing vertical/sample axis.
_MIN_SHARD_NDIM = 2


def require_obstore() -> None:
    """Verify the optional ``obstore`` dependency is installed.

    Raises:
        ImportError: If ``obstore`` is not installed.
    """
    if _OBSTORE_AVAILABLE:
        return
    msg = (
        "The 'obstore' package is required when using client='obstore'. Install via 'pip install multidimio[sharding]'."
    )
    raise ImportError(msg)


_S3_SCHEMES = frozenset({"s3", "s3a"})
_GCS_SCHEMES = frozenset({"gs", "gcs"})
_AZURE_SCHEMES = frozenset({"az", "azure", "abfs", "abfss", "adl"})
_GCS_ADC_TOKENS = frozenset({"google_default", "cloud", "cache"})


def _apply_endpoint_option(
    storage_options: dict[str, Any],
    client_opts: dict[str, Any],
    *,
    config: dict[str, Any],
    client_options: dict[str, Any],
    config_key: str,
) -> None:
    """Populate endpoint/base_url config and enable ``allow_http`` for plain HTTP endpoints."""
    endpoint = storage_options.get("endpoint_url") or client_opts.get("endpoint_url")
    if endpoint:
        endpoint_str = str(endpoint)
        config[config_key] = endpoint_str
        if endpoint_str.lower().startswith("http://"):
            client_options["allow_http"] = True


def _reject_unsupported_options(storage_options: dict[str, Any], provider: str, keys: tuple[str, ...]) -> None:
    """Raise ``TypeError`` if ``storage_options`` specifies any option unsupported by ``obstore``."""
    for key in keys:
        if storage_options.get(key):
            msg = f"fsspec {provider} storage option {key!r} is not supported by obstore."
            raise TypeError(msg)


def _translate_s3_options(
    storage_options: dict[str, Any],
    client_opts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate fsspec ``s3fs`` options into ``obstore`` S3 config and client options."""
    _reject_unsupported_options(storage_options, "S3", ("profile", "session"))

    config: dict[str, Any] = {}
    client_options: dict[str, Any] = {}

    _apply_endpoint_option(
        storage_options,
        client_opts,
        config=config,
        client_options=client_options,
        config_key="endpoint",
    )
    if storage_options.get("use_ssl") is False:
        client_options["allow_http"] = True

    verify = client_opts.get("verify")
    if verify is False:
        client_options["allow_invalid_certificates"] = True
    elif isinstance(verify, str):
        msg = "Custom CA bundle path in client_kwargs['verify'] is not supported by obstore."
        raise TypeError(msg)

    region = client_opts.get("region_name") or storage_options.get("region_name")
    if region:
        config["region"] = str(region)

    for fsspec_key, obstore_key in (("key", "access_key_id"), ("secret", "secret_access_key")):
        if storage_options.get(fsspec_key):
            config[obstore_key] = str(storage_options[fsspec_key])
    for fsspec_flag, obstore_flag in (("anon", "skip_signature"), ("requester_pays", "request_payer")):
        if storage_options.get(fsspec_flag):
            config[obstore_flag] = True

    token = storage_options.get("token")
    if token is not None:
        if not isinstance(token, str):
            msg = f"Unsupported S3 token type for obstore: {type(token).__name__}."
            raise TypeError(msg)
        if token:
            config["session_token"] = token

    _apply_s3_additional_kwargs(storage_options.get("s3_additional_kwargs"), config)
    _apply_s3_config_kwargs(storage_options.get("config_kwargs"), config)

    return config, client_options


_S3_ADDITIONAL_KEY_MAP: dict[str, str] = {
    "ServerSideEncryption": "server_side_encryption",
    "SSEKMSKeyId": "sse_kms_key_id",
}


def _apply_s3_additional_kwargs(additional: object, config: dict[str, Any]) -> None:
    """Translate supported ``s3_additional_kwargs`` or raise ``TypeError`` on unsupported keys."""
    if not additional:
        return
    if not isinstance(additional, dict):
        msg = f"Unsupported s3_additional_kwargs type for obstore: {type(additional).__name__}."
        raise TypeError(msg)
    for key, val in additional.items():
        if key in _S3_ADDITIONAL_KEY_MAP:
            if val:
                config[_S3_ADDITIONAL_KEY_MAP[key]] = str(val)
        elif key == "RequestPayer":
            if val:
                config["request_payer"] = True
        else:
            msg = f"fsspec S3 s3_additional_kwargs option {key!r} is not supported by obstore."
            raise TypeError(msg)


def _apply_s3_config_kwargs(config_kwargs: object, config: dict[str, Any]) -> None:
    """Translate supported ``config_kwargs`` or raise ``TypeError`` on unsupported keys."""
    if not config_kwargs:
        return
    if not isinstance(config_kwargs, dict):
        msg = f"Unsupported config_kwargs type for obstore: {type(config_kwargs).__name__}."
        raise TypeError(msg)
    for key, val in config_kwargs.items():
        if key == "signature_version":
            if isinstance(val, str) and val.lower() == "unsigned":
                config["skip_signature"] = True
            else:
                msg = f"fsspec S3 config_kwargs signature_version={val!r} is not supported by obstore."
                raise TypeError(msg)
        elif key == "s3" and isinstance(val, dict):
            for s3_key, s3_val in val.items():
                if s3_key == "addressing_style" and s3_val in ("virtual", "path"):
                    config["virtual_hosted_style_request"] = s3_val == "virtual"
                else:
                    msg = f"fsspec S3 config_kwargs['s3'][{s3_key!r}]={s3_val!r} is not supported by obstore."
                    raise TypeError(msg)
        else:
            msg = f"fsspec S3 config_kwargs option {key!r} is not supported by obstore."
            raise TypeError(msg)


def _translate_gcs_options(
    storage_options: dict[str, Any],
    client_opts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate fsspec ``gcsfs`` options into ``obstore`` GCS config and client options."""
    config: dict[str, Any] = {}
    client_options: dict[str, Any] = {}

    _apply_endpoint_option(
        storage_options,
        client_opts,
        config=config,
        client_options=client_options,
        config_key="base_url",
    )
    if storage_options.get("anon"):
        config["skip_signature"] = True

    token = storage_options.get("token")
    if token is not None:
        if token == "anon":  # noqa: S105 - GCS anonymous access sentinel, not a credential
            config["skip_signature"] = True
        elif isinstance(token, str) and token in _GCS_ADC_TOKENS:
            pass
        elif isinstance(token, dict):
            config["service_account_key"] = json.dumps(token)
        elif isinstance(token, str) and token:
            config["service_account"] = token
        elif not isinstance(token, str):
            msg = f"Unsupported GCS token type for obstore: {type(token).__name__}."
            raise TypeError(msg)

    return config, client_options


def _translate_azure_options(
    storage_options: dict[str, Any],
    client_opts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate fsspec ``adlfs`` options into ``obstore`` Azure config and client options."""
    _reject_unsupported_options(storage_options, "Azure", ("connection_string", "credential"))

    config: dict[str, Any] = {}
    client_options: dict[str, Any] = {}

    _apply_endpoint_option(
        storage_options,
        client_opts,
        config=config,
        client_options=client_options,
        config_key="endpoint",
    )
    if storage_options.get("anon"):
        config["skip_signature"] = True
    if storage_options.get("use_emulator"):
        config["use_emulator"] = True

    for fsspec_key, obstore_key in (
        ("account_name", "account_name"),
        ("account_key", "account_key"),
        ("sas_token", "sas_key"),
        ("tenant_id", "tenant_id"),
        ("client_id", "client_id"),
        ("client_secret", "client_secret"),
    ):
        val = storage_options.get(fsspec_key)
        if val:
            config[obstore_key] = str(val)

    return config, client_options


def _fsspec_options_to_obstore_config(
    storage_options: dict[str, Any] | None,
    *,
    scheme: str = "s3",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate common fsspec storage options to ``obstore.store.from_url`` config & client options."""
    if not storage_options:
        return {}, {}
    client_kwargs = storage_options.get("client_kwargs")
    client_opts = client_kwargs if isinstance(client_kwargs, dict) else {}

    if scheme in _S3_SCHEMES:
        return _translate_s3_options(storage_options, client_opts)
    if scheme in _GCS_SCHEMES:
        return _translate_gcs_options(storage_options, client_opts)
    if scheme in _AZURE_SCHEMES:
        return _translate_azure_options(storage_options, client_opts)
    return {}, {}


def _obstore_from_fsspec(store: ZarrFsspecStore, *, mkdir: bool = True) -> ObjectStore:
    """Construct an ``obstore`` store matching a Zarr ``FsspecStore``."""
    raw_proto = store.fs.protocol
    protocols = (raw_proto,) if isinstance(raw_proto, str) else tuple(raw_proto)
    if "file" in protocols or "local" in protocols:
        return obstore_store.LocalStore(prefix=store.path, mkdir=mkdir)
    if "memory" in protocols:
        msg = "fsspec MemoryFileSystem cannot be shared with obstore; use Zarr ObjectStore(MemoryStore()) instead."
        raise TypeError(msg)

    if "gs" in protocols or "gcs" in protocols:
        scheme = "gs"
    elif "s3" in protocols or "s3a" in protocols:
        scheme = "s3"
    else:
        scheme = protocols[0]

    url = f"{scheme}://{store.path.lstrip('/')}"
    config, client_options = _fsspec_options_to_obstore_config(
        getattr(store.fs, "storage_options", None),
        scheme=scheme,
    )
    if client_options:
        return cast("ObjectStore", obstore_store.from_url(url, client_options=client_options, **config))  # type: ignore[call-overload]
    return cast("ObjectStore", obstore_store.from_url(url, **config))  # type: ignore[call-overload]


def _resolve_obstore(store_path: StorePath, *, mkdir: bool = True) -> tuple[ObjectStore, str]:
    """Resolve an ``obstore`` store handle and key prefix from a Zarr v3 ``StorePath``.

    Args:
        store_path: Target Zarr array ``StorePath``.
        mkdir: Whether to create missing local directories when constructing a ``LocalStore``.

    Returns:
        Tuple of ``(object_store, key_prefix)`` where ``key_prefix`` has no leading or trailing
        slashes.

    Raises:
        TypeError: If the Zarr store is not an ``obstore``-compatible backend.
    """
    require_obstore()
    store = store_path.store
    prefix = store_path.path.strip("/")

    if isinstance(store, ZarrObjectStore):
        return store.store, prefix
    if isinstance(store, ZarrLocalStore):
        return obstore_store.LocalStore(prefix=store.root, mkdir=mkdir), prefix
    if isinstance(store, ZarrFsspecStore):
        return _obstore_from_fsspec(store, mkdir=mkdir), prefix

    msg = (
        "Sharded streaming operations require an obstore-compatible Zarr store "
        f"(LocalStore, FsspecStore, or ObjectStore), got {type(store).__name__}."
    )
    raise TypeError(msg)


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
        """Build a :class:`ShardLayout` when ``data_array`` supports direct streaming assembly.

        Inspects metadata and evolves Zarr v3 inner/index codecs without performing any store I/O.
        Returns ``None`` on unsharded arrays or unsupported codec/layout configurations.

        Args:
            data_array: Target Zarr array.
            read_only: When True, avoid creating local directories when resolving ``LocalStore``.

        Returns:
            A :class:`ShardLayout` when direct streaming shard assembly applies, otherwise ``None``.
        """
        if data_array.shards is None or data_array.ndim < _MIN_SHARD_NDIM:
            return None
        require_obstore()
        if not _ZARR_INTERNALS_AVAILABLE:
            logger.warning("Zarr v3 shard-assembly internals unavailable; falling back to standard Zarr writes.")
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
                "falling back to standard Zarr writes.",
                data_array.name,
                len(metadata.codecs) if isinstance(metadata, ArrayV3Metadata) else 0,
                bool(getattr(metadata, "storage_transformers", None)),
                data_array.config.order,
            )
            return None

        codec = metadata.codecs[0]
        if not isinstance(codec, ShardingCodec) or codec.index_location != "end":
            logger.warning(
                "Sharded array %r uses non-trailing index or custom codec pipeline; "
                "falling back to standard Zarr writes.",
                data_array.name,
            )
            return None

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
            logger.warning("Direct shard assembly unavailable (%s); falling back to standard Zarr writes.", exc)
            return None

        object_store, key_prefix = _resolve_obstore(data_array.store_path, mkdir=not read_only)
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
        obstore_error: tuple[type[BaseException], ...] = (
            (TypeError, obstore.exceptions.BaseError) if _OBSTORE_AVAILABLE else (TypeError,)
        )
        try:
            return cls.from_array(data_array, read_only=read_only)
        except obstore_error as exc:
            logger.warning(
                "Could not initialize obstore for sharded array %r (%s); falling back to standard fsspec path.",
                data_array.name,
                exc,
            )
            return None


async def _write_chunk_async(writer: AsyncWritableFile, payload: bytearray) -> None:
    """Stream one spatial block's encoded inner chunks into an open ``obstore`` writer."""
    await writer.write(payload)


async def _close_shard_async(
    prev: Future[None] | None,
    writer: AsyncWritableFile,
    index_bytes: bytes,
) -> None:
    """Wait for the shard's previous write, append its trailing index, and commit atomically."""
    if prev is not None:
        await asyncio.wrap_future(prev)
    await writer.write(index_bytes)
    await writer.close()


class ShardColumn:
    """Stream-encode and commit all time shards for one spatial shard column via ``obstore``.

    Reuses a single inner-chunk encoding buffer across all time chunks and streams each encoded
    inner chunk immediately into an ``obstore`` :class:`AsyncWritableFile` opened lazily per
    non-empty time shard. Passing ``finalize=True`` on the final spatial block appends each time
    shard's trailing index and begins committing it concurrently before :meth:`flush` returns.
    """

    def __init__(
        self,
        layout: ShardLayout,
        spatial_slices: tuple[slice, ...],
        n_samples: int,
    ) -> None:
        if len(spatial_slices) != len(layout.shard_shape) - 1:
            msg = f"ShardColumn expected {len(layout.shard_shape) - 1} spatial slices, got {len(spatial_slices)}."
            raise ValueError(msg)
        for axis, (s, d) in enumerate(zip(spatial_slices, layout.shard_shape[:-1], strict=True)):
            if s.start is None or s.start < 0 or s.start % d != 0:
                msg = (
                    f"ShardColumn spatial slice on axis {axis} ({s}) must start at a non-negative "
                    f"multiple of shard extent {d}."
                )
                raise ValueError(msg)
        self._layout = layout
        self._n_samples = n_samples
        self._chunk = np.empty(layout.chunk_shape, dtype=layout.dtype)
        shard_spatial = tuple(s.start // d for s, d in zip(spatial_slices, layout.shard_shape[:-1], strict=True))
        n_time_shards = -(-n_samples // layout.shard_shape[-1])
        prefix = layout.key_prefix
        self._paths = [
            f"{prefix}/{chunk_key}" if prefix else chunk_key
            for chunk_key in (layout.metadata.encode_chunk_key((*shard_spatial, t)) for t in range(n_time_shards))
        ]
        self._writers: list[AsyncWritableFile | None] = [None] * n_time_shards
        self._offsets: list[int] = [0] * n_time_shards
        self._indices: list[np.ndarray | None] = [
            np.full((*layout.chunks_per_shard, 2), _EMPTY_CHUNK_SENTINEL, dtype="<u8", order="C")
            for _ in range(n_time_shards)
        ]
        self._in_flight: list[Future[None] | None] = [None] * n_time_shards
        self._first_error: BaseException | None = None
        self._finalized = False
        self._flushed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        if exc_type is not None or not self._flushed:
            self.abort()

    def _encode_chunk(self) -> Buffer | None:
        layout = self._layout
        return encode_or_elide_chunk(
            get_ndbuffer_class().from_numpy_array(self._chunk),
            layout.chunk_spec,
            layout.inner_transform.encode_chunk,
        )

    def _encode_index(self, offsets_and_lengths: np.ndarray) -> bytes:
        layout = self._layout
        index_nd = get_ndbuffer_class().from_numpy_array(offsets_and_lengths)
        index_bytes = layout.index_transform.encode_chunk(index_nd, layout.index_spec)
        if index_bytes is None or len(index_bytes) != layout.expected_index_size:
            msg = "Encoded shard index size differs from the size readers expect."
            raise RuntimeError(msg)
        return bytes(index_bytes.as_numpy_array())

    def _wait_slot(self, shard_index: int) -> None:
        """Wait for any in-flight write on ``shard_index`` and record its failure, if any."""
        fut = self._in_flight[shard_index]
        if fut is None:
            return
        self._in_flight[shard_index] = None
        exc = fut.exception()
        if exc is not None and self._first_error is None:
            self._first_error = exc

    def _settle_all(self) -> None:
        """Wait for every in-flight async operation across all time shards."""
        active = [fut for fut in self._in_flight if fut is not None]
        if active:
            futures_wait(active)
        for shard_index in range(len(self._in_flight)):
            fut = self._in_flight[shard_index]
            if fut is None:
                continue
            self._in_flight[shard_index] = None
            exc = fut.exception()
            if exc is not None and self._first_error is None:
                self._first_error = exc

    def _finalize_shard(self, shard_index: int) -> None:
        """Append the trailing index and asynchronously close one non-empty time shard."""
        writer = self._writers[shard_index]
        index_table = self._indices[shard_index]
        self._writers[shard_index] = None
        self._indices[shard_index] = None
        if writer is None or index_table is None:
            return

        index_bytes = self._encode_index(index_table)
        prev = self._in_flight[shard_index]
        self._in_flight[shard_index] = asyncio.run_coroutine_threadsafe(
            _close_shard_async(prev, writer, index_bytes),
            zarr_get_loop(),
        )

    def _raise_if_failed(self) -> None:
        """Abort open writers and re-raise the first recorded streaming error, if any."""
        if self._first_error is not None:
            err = self._first_error
            self._first_error = None
            self.abort()
            raise err

    def write(
        self,
        block: tuple[slice, ...],
        live: tuple[np.ndarray, ...],
        samples: np.ndarray,
        *,
        finalize: bool = False,
    ) -> None:
        """Encode one inner-chunk spatial column and stream non-empty chunks into each time shard.

        Args:
            block: Spatial slices of the inner chunk within the shard column.
            live: Non-empty trace coordinates within ``block``.
            samples: Decoded trace samples ordered to match ``live``.
            finalize: When True, append each time shard's trailing index and begin closing it
                immediately after its final depth chunks are streamed.

        Raises:
            RuntimeError: If called after ``finalize=True`` or :meth:`flush`.
        """
        if self._flushed or self._finalized:
            msg = "Cannot write to a ShardColumn after flush() or finalize."
            raise RuntimeError(msg)
        if finalize:
            self._finalized = True

        layout = self._layout
        chunk_spatial = layout.chunk_shape[:-1]
        chunk_depth = layout.chunk_shape[-1]
        local = tuple(b.start // c for b, c in zip(block, chunk_spatial, strict=True))
        flat_live = np.ravel_multi_index(live, chunk_spatial)
        chunk_2d = self._chunk.reshape(-1, chunk_depth)

        for shard_index in range(len(self._paths)):
            index_table = self._indices[shard_index]
            if index_table is None:
                continue

            payload = bytearray()
            for depth_index in range(layout.chunks_per_shard[-1]):
                start = shard_index * layout.shard_shape[-1] + depth_index * chunk_depth
                if start >= self._n_samples:
                    break
                width = min(chunk_depth, self._n_samples - start)
                self._chunk.fill(layout.fill_value)
                chunk_2d[flat_live, :width] = samples[:, start : start + width]
                encoded = self._encode_chunk()
                if encoded is None:
                    continue
                data = encoded.as_numpy_array()
                offset = self._offsets[shard_index]
                payload.extend(data)
                self._offsets[shard_index] = offset + data.nbytes
                index_table[(*local, depth_index)] = (offset, data.nbytes)

            if payload:
                self._wait_slot(shard_index)
                self._raise_if_failed()
                writer = self._writers[shard_index]
                if writer is None:
                    writer = obstore.open_writer_async(
                        layout.object_store,
                        self._paths[shard_index],
                        buffer_size=SHARD_STREAM_BUFFER_BYTES,
                        max_concurrency=SHARD_WRITE_CONCURRENCY,
                    )
                    self._writers[shard_index] = writer
                self._in_flight[shard_index] = asyncio.run_coroutine_threadsafe(
                    _write_chunk_async(writer, payload),
                    zarr_get_loop(),
                )

            if finalize:
                self._finalize_shard(shard_index)

    def abort(self) -> None:
        """Settle in-flight operations and drop open writers without committing partial shards.

        Note:
            ``obstore``'s ``WritableFile`` does not currently expose an explicit ``abort()`` API.
            Dropping open writers prevents partial shards from becoming visible objects, but on
            S3/GCS any multipart parts already uploaded beyond ``SHARD_STREAM_BUFFER_BYTES`` remain
            incomplete until the bucket's incomplete-multipart-upload lifecycle rule expires them.
        """
        self._flushed = True
        self._settle_all()
        for shard_index in range(len(self._writers)):
            self._writers[shard_index] = None
            self._indices[shard_index] = None

    def flush(self) -> None:
        """Finalize any remaining non-empty time shards and wait for all uploads to commit."""
        if self._flushed:
            return
        self._flushed = True
        try:
            if self._first_error is None:
                for shard_index in range(len(self._paths)):
                    self._finalize_shard(shard_index)
        finally:
            self._settle_all()
            for shard_index in range(len(self._writers)):
                self._writers[shard_index] = None
                self._indices[shard_index] = None
        if self._first_error is not None:
            err = self._first_error
            self._first_error = None
            raise err
