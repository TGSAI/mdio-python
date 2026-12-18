"""Lazy ``obstore`` runtime, store binding, and SEG-Y input resolution."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from urllib.parse import quote

from fsspec import config as fsspec_config
from zarr.storage import FsspecStore as ZarrFsspecStore
from zarr.storage import LocalStore as ZarrLocalStore
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.constants import OBSTORE_CLIENT
from mdio.segy._async import storage_loop
from mdio.segy._obstore_options import CLOUD_PROTOCOLS
from mdio.segy._obstore_options import UnsupportedObstoreConfigError
from mdio.segy._obstore_options import store_options

# Check availability without importing obstore eagerly so bare `import mdio` neither pays native
# import cost nor initializes Rust worker threads.
_OBSTORE_AVAILABLE: bool = find_spec("obstore") is not None

if TYPE_CHECKING:
    import asyncio
    from types import ModuleType

    from fsspec import AbstractFileSystem
    from obstore.store import ObjectStore
    from upath import UPath
    from zarr.storage import StorePath


logger = logging.getLogger(__name__)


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


@cache
def get_obstore() -> ModuleType:
    """Return the lazily imported ``obstore`` module."""
    require_obstore()
    return import_module("obstore")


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
    return storage_loop("obstore")


_PROTOCOLS = {"file": ("file", "local"), **CLOUD_PROTOCOLS}


def _merge_fsspec_config(scheme: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``fsspec.config.conf`` defaults for ``scheme`` with explicit ``options`` winning."""
    merged: dict[str, Any] = {}
    for proto in _PROTOCOLS[scheme]:
        if isinstance(proto_conf := fsspec_config.conf.get(proto), Mapping):
            merged.update(proto_conf)
    merged.update(options)
    return merged


def _canonical_scheme(raw_protocol: str | tuple[str, ...]) -> str:
    """Map an fsspec protocol string or tuple to a canonical obstore scheme."""
    protocols = {raw_protocol.lower()} if isinstance(raw_protocol, str) else {p.lower() for p in raw_protocol}
    if "" in protocols:
        return "file"
    if "memory" in protocols:
        msg = "fsspec MemoryFileSystem cannot be shared with obstore; use Zarr ObjectStore(MemoryStore()) instead."
        raise UnsupportedObstoreConfigError(msg)
    for scheme, aliases in _PROTOCOLS.items():
        if not protocols.isdisjoint(aliases):
            return scheme
    msg = f"Unsupported fsspec protocol for direct obstore I/O: {raw_protocol!r}."
    raise UnsupportedObstoreConfigError(msg)


@dataclass(frozen=True, slots=True)
class _RemoteStore:
    url: str
    options: dict[str, Any] = field(repr=False)


type StoreSpec = ObjectStore | Path | _RemoteStore


def _remote_store(scheme: str, path: str, options: Mapping[str, Any]) -> _RemoteStore:
    url = f"{scheme}://{quote(path.lstrip('/'), safe='/:@')}"
    return _RemoteStore(url, store_options(scheme, options))


def _classify_fsspec_store(fs: AbstractFileSystem, path: str) -> StoreSpec:
    """Translate a filesystem and root path without initializing the native runtime."""
    scheme = _canonical_scheme(fs.protocol)
    if scheme == "file":
        return Path(path)
    options = getattr(fs, "storage_options", None)
    if not isinstance(options, Mapping):
        msg = f"Cannot determine storage options for {scheme} filesystem."
        raise UnsupportedObstoreConfigError(msg)
    return _remote_store(scheme, path, options)


def open_store(spec: StoreSpec, *, mkdir: bool) -> ObjectStore:
    """Bind a validated backend in its owning process."""
    module = get_obstore()
    try:
        store: ObjectStore
        if isinstance(spec, Path):
            store = module.store.LocalStore(prefix=spec, mkdir=mkdir)
        elif isinstance(spec, _RemoteStore):
            store = module.store.from_url(spec.url, **spec.options)
        else:
            store = spec
        return store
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
        UnsupportedObstoreConfigError: If the path/options cannot be faithfully translated
            to ``obstore``.
    """
    require_obstore()
    scheme = _canonical_scheme(input_path.protocol)
    raw_options = input_path.storage_options if storage_options is None else storage_options
    options = _merge_fsspec_config(scheme, raw_options)
    if scheme == "file":
        if options:
            msg = f"Unsupported local storage options for obstore: {sorted(options)}."
            raise UnsupportedObstoreConfigError(msg)
        return input_path.path, {}
    remote = _remote_store(scheme, input_path.path, options)
    return remote.url, remote.options


def classify_zarr_store(store_path: StorePath) -> StoreSpec:
    """Validate a Zarr ``StorePath`` purely in Python without importing or initializing ``obstore``."""
    require_obstore()
    store = store_path.store

    if isinstance(store, ZarrObjectStore):
        return cast("ObjectStore", store.store)
    if isinstance(store, ZarrLocalStore):
        return store.root
    if isinstance(store, ZarrFsspecStore):
        return _classify_fsspec_store(store.fs, store.path)

    msg = (
        "Sharded streaming operations require an obstore-compatible Zarr store "
        f"(LocalStore, FsspecStore, or ObjectStore), got {type(store).__name__}."
    )
    raise UnsupportedObstoreConfigError(msg)
