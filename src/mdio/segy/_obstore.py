"""Lazy ``obstore`` runtime, store binding and SEG-Y range reads."""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
from dataclasses import dataclass
from dataclasses import field
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol
from typing import cast
from urllib.parse import quote

from zarr.storage import FsspecStore as ZarrFsspecStore
from zarr.storage import LocalStore as ZarrLocalStore
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.constants import OBSTORE_CLIENT
from mdio.segy._async import bounded_reads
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
    from collections.abc import Awaitable
    from collections.abc import Callable

    from fsspec import AbstractFileSystem
    from obstore import AsyncWritableFile
    from obstore import Bytes
    from obstore import GetOptions
    from obstore import GetResult
    from obstore.store import ObjectStore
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

    def get_range(
        self,
        store: ObjectStore,
        path: str,
        *,
        start: int,
        end: int,
    ) -> Bytes: ...

    def get_range_async(
        self,
        store: ObjectStore,
        path: str,
        *,
        start: int,
        end: int,
    ) -> Awaitable[Bytes]: ...

    def get_ranges(
        self,
        store: ObjectStore,
        path: str,
        *,
        starts: list[int],
        ends: list[int],
        coalesce: int = ...,
    ) -> list[Bytes]: ...

    def get_ranges_async(
        self,
        store: ObjectStore,
        path: str,
        *,
        starts: list[int],
        ends: list[int],
    ) -> Awaitable[list[Bytes]]: ...


logger = logging.getLogger(__name__)

_OBSTORE_PID: int | None = None
_obstore_mod: _ObstoreModule | None = None


def _assert_not_forked() -> None:
    """Reject a forked child if the parent already initialized obstore's native runtime."""
    if _OBSTORE_PID is not None and os.getpid() != _OBSTORE_PID:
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


def _protocols(fs: AbstractFileSystem) -> tuple[str, ...]:
    raw_proto = fs.protocol
    return (raw_proto,) if isinstance(raw_proto, str) else tuple(raw_proto)


def _is_local_fs(fs: AbstractFileSystem) -> bool:
    protocols = _protocols(fs)
    return "file" in protocols or "local" in protocols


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


def _classify_fsspec_store(fs: AbstractFileSystem, path: str) -> StoreSpec:
    """Translate a filesystem and root path without initializing the native runtime."""
    if _is_local_fs(fs):
        return _LocalStore(path)
    protocols = _protocols(fs)
    if "memory" in protocols:
        msg = "fsspec MemoryFileSystem cannot be shared with obstore; use Zarr ObjectStore(MemoryStore()) instead."
        raise UnsupportedObstoreConfigError(msg)

    if GCS_SCHEMES.intersection(protocols):
        scheme = "gs"
    elif S3_SCHEMES.intersection(protocols):
        scheme = "s3"
    elif AZURE_SCHEMES.intersection(protocols):
        scheme = "abfs"
    else:
        msg = f"Unsupported fsspec protocol for direct obstore I/O: {fs.protocol!r}."
        raise UnsupportedObstoreConfigError(msg)

    encoded_path = quote(path.lstrip("/"), safe="/:@")
    url = f"{scheme}://{encoded_path}"
    options = getattr(fs, "storage_options", None)
    if not isinstance(options, dict):
        msg = f"Cannot determine storage options for {scheme} filesystem."
        raise UnsupportedObstoreConfigError(msg)
    return _RemoteStore(url, store_options(scheme, options))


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


def open_range_reader(fs: AbstractFileSystem, path: str) -> Callable[[list[int], list[int]], list[Bytes]] | None:
    """Bind one reusable, buffer-returning reader to a SEG-Y file for the worker lifetime."""
    require_obstore()
    try:
        _assert_not_forked()
        if _is_local_fs(fs):
            local_path = Path(path)
            parent, name = str(local_path.parent), local_path.name
        else:
            parent, sep, name = path.rpartition("/")
            if not sep or not parent or not name:
                msg = f"Cannot split remote object path {path!r} into parent prefix and object name for obstore."
                raise UnsupportedObstoreConfigError(msg)
        store = open_store(_classify_fsspec_store(fs, parent), mkdir=False)
    except UnsupportedObstoreConfigError as exc:
        logger.warning("Could not initialize obstore SEG-Y reader (%s); falling back to fsspec.", exc)
        return None

    def read(starts: list[int], ends: list[int]) -> list[Bytes]:
        obstore_mod = get_obstore()
        if len(starts) == 1:
            return [obstore_mod.get_range(store, name, start=starts[0], end=ends[0])]
        # Even coalesce=0 can merge adjacent requests. Preserve the planner's
        # parallel ~8 MiB splits for contiguous scans; scattered runs can number
        # in the thousands, so leave their scheduling to Rust.
        if starts[1:] == ends[:-1]:
            requests = (
                obstore_mod.get_range_async(store, name, start=a, end=b) for a, b in zip(starts, ends, strict=True)
            )
            return asyncio.run_coroutine_threadsafe(bounded_reads(requests), get_obstore_loop()).result()
        return obstore_mod.get_ranges(store, name, starts=starts, ends=ends, coalesce=0)

    return read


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
