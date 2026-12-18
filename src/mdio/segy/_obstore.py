"""Lazy ``obstore`` runtime, store binding, and SEG-Y input resolution."""

from __future__ import annotations

import importlib
import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from importlib.util import find_spec
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol
from typing import cast
from urllib.parse import quote

from fsspec import config as fsspec_config
from zarr.storage import FsspecStore as ZarrFsspecStore
from zarr.storage import LocalStore as ZarrLocalStore
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.constants import OBSTORE_CLIENT
from mdio.segy._async import storage_loop
from mdio.segy._obstore_options import AZURE_SCHEMES
from mdio.segy._obstore_options import GCS_SCHEMES
from mdio.segy._obstore_options import S3_SCHEMES
from mdio.segy._obstore_options import UnsupportedObstoreConfigError
from mdio.segy._obstore_options import store_options


class _ForkedObstoreError(UnsupportedObstoreConfigError):
    """A forked child cannot use the parent's native obstore runtime."""


# Check availability without importing obstore eagerly so bare `import mdio` neither pays native
# import cost nor initializes Rust worker threads before a caller calls os.fork().
_OBSTORE_AVAILABLE: bool = find_spec("obstore") is not None

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Awaitable
    from pathlib import Path

    from fsspec import AbstractFileSystem
    from obstore import AsyncWritableFile
    from obstore import Bytes
    from obstore import GetOptions
    from obstore import GetResult
    from obstore.store import ObjectStore
    from upath import UPath
    from zarr.storage import StorePath


class _StoreModule(Protocol):
    def LocalStore(self, *, prefix: str | Path, mkdir: bool) -> ObjectStore: ...  # noqa: N802

    def from_url(self, url: str, **options: object) -> ObjectStore: ...


class _Exceptions(Protocol):
    BaseError: type[Exception]
    NotFoundError: type[Exception]


class _ObstoreModule(Protocol):
    """Typed subset of ``obstore`` functions used by MDIO's direct I/O modules."""

    store: _StoreModule
    exceptions: _Exceptions

    def open_writer_async(
        self,
        store: ObjectStore,
        path: str,
        *,
        buffer_size: int = ...,
        max_concurrency: int = ...,
    ) -> AsyncWritableFile: ...

    def delete(self, store: ObjectStore, paths: str) -> None: ...

    def get_async(
        self,
        store: ObjectStore,
        path: str,
        *,
        options: GetOptions | None = ...,
    ) -> Awaitable[GetResult]: ...

    def get_ranges_async(
        self,
        store: ObjectStore,
        path: str,
        *,
        starts: list[int],
        ends: list[int],
    ) -> Awaitable[list[Bytes]]: ...


logger = logging.getLogger(__name__)

# Best-effort guardrail: forking after obstore is loaded is unsupported (callers
# must use ``spawn``). ``register_at_fork`` cannot prevent deadlocks inside
# ``os.fork()`` on a multi-threaded parent, C-level ``fork()`` before MDIO pins
# ``_OBSTORE_PID``, or forks that happen before this module is imported.
_OBSTORE_PID: int | None = None
_FORKED_CHILD = False
_obstore_mod: _ObstoreModule | None = None


def _after_fork() -> None:
    global _FORKED_CHILD  # noqa: PLW0603
    _FORKED_CHILD = _FORKED_CHILD or "obstore" in sys.modules


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _assert_not_forked() -> None:
    """Best-effort guard rejecting a forked child that inherited obstore; use ``spawn``."""
    if _FORKED_CHILD or (_OBSTORE_PID is not None and os.getpid() != _OBSTORE_PID):
        msg = "Cannot reuse obstore after fork; use spawn for direct I/O."
        raise _ForkedObstoreError(msg)


def _check_obstore_process() -> None:
    """Pin the runtime PID on first obstore use and reject forked children inheriting it."""
    global _OBSTORE_PID  # noqa: PLW0603
    _assert_not_forked()
    if _OBSTORE_PID is None:
        _OBSTORE_PID = os.getpid()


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


def get_obstore() -> _ObstoreModule:
    """Return the lazily imported ``obstore`` module."""
    global _obstore_mod  # noqa: PLW0603
    _check_obstore_process()
    if _obstore_mod is None:
        require_obstore()
        _obstore_mod = cast("_ObstoreModule", importlib.import_module("obstore"))
    return _obstore_mod


def is_obstore_not_found(exc: BaseException) -> bool:
    """Return True if ``exc`` is a missing-object error from Python or ``obstore``."""
    if isinstance(exc, FileNotFoundError):
        return True
    return _obstore_mod is not None and isinstance(exc, _obstore_mod.exceptions.NotFoundError)


def warn_unsharded_obstore_fallback(operation: str, fallback: str) -> None:
    """Log the standard warning when ``client='obstore'`` falls back on an unsharded array."""
    logger.warning(
        "Experimental 'obstore' %s is unsupported for unsharded arrays; falling back to standard %s.",
        operation,
        fallback,
    )


def resolve_obstore_client(client: object) -> bool:
    """Validate the storage selector at the conversion boundary."""
    if client is None:
        return False
    if isinstance(client, str) and client == OBSTORE_CLIENT:
        require_obstore()
        return True
    msg = f"Unsupported client {client!r}. Expected None or {OBSTORE_CLIENT!r}."
    raise ValueError(msg)


def get_obstore_loop() -> asyncio.AbstractEventLoop:
    """Return a lazily-started daemon asyncio loop dedicated to ``obstore`` async I/O."""
    _check_obstore_process()
    return storage_loop("obstore")


_LOCAL_PROTOCOLS = frozenset({"", "file", "local"})
_FSSPEC_CONF_PROTOCOLS: dict[str, tuple[str, ...]] = {
    "file": ("file", "local"),
    "s3": ("s3", "s3a"),
    "gs": ("gs", "gcs"),
    "abfs": ("abfs", "az", "abfss", "azure", "adl"),
}


def _protocols(raw_protocol: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(raw_protocol, str):
        return (raw_protocol.lower(),)
    return tuple(proto.lower() for proto in raw_protocol)


def _is_local_protocol(raw_protocol: str | tuple[str, ...]) -> bool:
    return bool(_LOCAL_PROTOCOLS.intersection(_protocols(raw_protocol)))


def _merge_fsspec_config(scheme: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``fsspec.config.conf`` defaults for ``scheme`` with explicit ``options`` winning."""
    merged: dict[str, Any] = {}
    for proto in _FSSPEC_CONF_PROTOCOLS.get(scheme, (scheme,)):
        if isinstance(proto_conf := fsspec_config.conf.get(proto), Mapping):
            merged.update(proto_conf)
    merged.update(options)
    return merged


def _canonical_cloud_scheme(raw_protocol: str | tuple[str, ...]) -> str:
    """Map an fsspec protocol string or tuple to a canonical obstore cloud scheme."""
    protocols = _protocols(raw_protocol)
    if "memory" in protocols:
        msg = "fsspec MemoryFileSystem cannot be shared with obstore; use Zarr ObjectStore(MemoryStore()) instead."
        raise UnsupportedObstoreConfigError(msg)
    if GCS_SCHEMES.intersection(protocols):
        return "gs"
    if S3_SCHEMES.intersection(protocols):
        return "s3"
    if AZURE_SCHEMES.intersection(protocols):
        return "abfs"
    msg = f"Unsupported fsspec protocol for direct obstore I/O: {raw_protocol!r}."
    raise UnsupportedObstoreConfigError(msg)


@dataclass(frozen=True, slots=True)
class _ExistingStore:
    store: ObjectStore


@dataclass(frozen=True, slots=True)
class _LocalStore:
    root: str | Path


@dataclass(frozen=True, slots=True)
class _RemoteStore:
    url: str
    options: dict[str, Any] = field(repr=False)


type StoreSpec = _ExistingStore | _LocalStore | _RemoteStore


def _build_remote_store_spec(
    raw_protocol: str | tuple[str, ...],
    path: str,
    options: object,
    *,
    require_object_key: bool = False,
    merge_fsspec_config: bool = False,
) -> _RemoteStore:
    """Canonicalize protocol, validate/quote the remote path, and translate fsspec options."""
    scheme = _canonical_cloud_scheme(raw_protocol)
    stripped = path.lstrip("/")
    if require_object_key:
        bucket, sep, key = stripped.partition("/")
        segments = key.split("/")
        if bucket in ("", ".", "..") or not sep or any(seg in ("", ".", "..") for seg in segments):
            msg = "Remote obstore SEG-Y input requires a bucket/container and normalized object key."
            raise UnsupportedObstoreConfigError(msg)
    if not isinstance(options, Mapping):
        msg = f"Cannot determine storage options for {scheme} filesystem."
        raise UnsupportedObstoreConfigError(msg)
    effective_options = _merge_fsspec_config(scheme, options) if merge_fsspec_config else dict(options)
    return _RemoteStore(f"{scheme}://{quote(stripped, safe='/:@')}", store_options(scheme, effective_options))


def _classify_fsspec_store(fs: AbstractFileSystem, path: str) -> StoreSpec:
    """Translate a filesystem and root path without initializing the native runtime."""
    if _is_local_protocol(fs.protocol):
        return _LocalStore(path)
    return _build_remote_store_spec(fs.protocol, path, getattr(fs, "storage_options", None))


def open_store(spec: StoreSpec, *, mkdir: bool) -> ObjectStore:
    """Bind a validated backend in its owning process."""
    module = get_obstore()
    try:
        if isinstance(spec, _ExistingStore):
            return spec.store
        if isinstance(spec, _LocalStore):
            return module.store.LocalStore(prefix=spec.root, mkdir=mkdir)
        return module.store.from_url(spec.url, **spec.options)
    except module.exceptions.BaseError as exc:
        msg = "Could not initialize the native obstore backend."
        raise UnsupportedObstoreConfigError(msg) from exc


def resolve_segy_obstore_input(
    input_path: UPath,
    *,
    storage_options: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve a SEG-Y ``UPath`` into ``(url, storage_options)`` for ``segy``'s obstore backend.

    Args:
        input_path: Normalized SEG-Y input path.
        storage_options: Optional effective fsspec storage options (defaults to
            ``input_path.storage_options``). ``fsspec.config.conf`` defaults for the
            protocol are merged underneath with explicit options taking precedence.

    Returns:
        ``(url, storage_options)`` ready for ``SegyFileSettings(storage_backend="obstore", ...)``.

    Raises:
        UnsupportedObstoreConfigError: If the process is a forked child or the path/options
            cannot be faithfully translated to ``obstore``.
    """
    require_obstore()
    _assert_not_forked()
    protocol = input_path.protocol
    raw_options = input_path.storage_options if storage_options is None else storage_options
    if _is_local_protocol(protocol):
        options = _merge_fsspec_config("file", raw_options)
        if options:
            msg = f"Unsupported local storage options for obstore: {sorted(options)}."
            raise UnsupportedObstoreConfigError(msg)
        return input_path.path, {}
    remote = _build_remote_store_spec(
        protocol,
        input_path.path,
        raw_options,
        require_object_key=True,
        merge_fsspec_config=True,
    )
    return remote.url, remote.options


def classify_zarr_store(store_path: StorePath) -> StoreSpec:
    """Validate a Zarr ``StorePath`` purely in Python without importing or initializing ``obstore``."""
    require_obstore()
    _assert_not_forked()
    store = store_path.store

    if isinstance(store, ZarrObjectStore):
        return _ExistingStore(store.store)
    if isinstance(store, ZarrLocalStore):
        return _LocalStore(store.root)
    if isinstance(store, ZarrFsspecStore):
        return _classify_fsspec_store(store.fs, store.path)

    msg = (
        "Sharded streaming operations require an obstore-compatible Zarr store "
        f"(LocalStore, FsspecStore, or ObjectStore), got {type(store).__name__}."
    )
    raise UnsupportedObstoreConfigError(msg)
