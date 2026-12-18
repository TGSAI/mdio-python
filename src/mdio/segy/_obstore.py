"""Lazy ``obstore`` runtime and native storage for SEG-Y conversions."""

from __future__ import annotations

import logging
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING
from urllib.parse import quote

from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.constants import OBSTORE_CLIENT
from mdio.segy._async import storage_loop

# Check availability without importing obstore eagerly so bare `import mdio` neither pays native
# import cost nor initializes Rust worker threads.
_OBSTORE_AVAILABLE: bool = find_spec("obstore") is not None

if TYPE_CHECKING:
    import asyncio
    from types import ModuleType

    from upath import UPath

    from mdio.api.io import MDIOStore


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
        "Direct shard %s is unsupported for unsharded arrays; falling back to standard %s.",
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


def obstore_url(path: UPath) -> str:
    """Keep local filenames literal and escape reserved characters in remote object keys."""
    if path.protocol in ("", "file", "local"):
        return path.path
    return quote(path.as_posix(), safe="/:@")


def resolve_mdio_store(path: UPath, *, read_only: bool) -> MDIOStore:
    """Use Zarr's local path handling or share one native cloud store with Zarr and direct shard I/O."""
    if path.protocol in ("", "file", "local"):
        return path
    if path.protocol == "memory":
        msg = "An obstore memory:// URL creates an isolated store that cannot be shared across conversions."
        raise ValueError(msg)
    store = get_obstore().store.from_url(obstore_url(path), **path.storage_options)
    return ZarrObjectStore(store, read_only=read_only)
