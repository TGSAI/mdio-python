"""Shared ``obstore`` dependency gating, cloud option translation, and async loop management."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from urllib.parse import quote

from zarr.storage import FsspecStore as ZarrFsspecStore
from zarr.storage import LocalStore as ZarrLocalStore
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.constants import OBSTORE_CLIENT
from mdio.segy._async import start_async_loop


class _ForkedObstoreError(RuntimeError):
    """A forked child cannot use the parent's native obstore runtime."""


try:
    import obstore as obstore  # noqa: PLC0414 - explicit re-export for mypy strict mode
    import obstore.store as obstore_store

    OBSTORE_ERRORS: tuple[type[BaseException], ...] = (TypeError, _ForkedObstoreError, obstore.exceptions.BaseError)
    _OBSTORE_AVAILABLE = True
except ImportError:
    obstore = None  # type: ignore[assignment]
    obstore_store = None  # type: ignore[assignment]
    OBSTORE_ERRORS = (TypeError,)
    _OBSTORE_AVAILABLE = False

if TYPE_CHECKING:
    from collections.abc import Callable

    from fsspec import AbstractFileSystem
    from obstore import Bytes
    from obstore.store import ObjectStore
    from zarr.storage import StorePath

logger = logging.getLogger(__name__)

_S3_SCHEMES = frozenset({"s3", "s3a"})
_GCS_SCHEMES = frozenset({"gs", "gcs"})
_AZURE_SCHEMES = frozenset({"az", "azure", "abfs", "abfss", "adl"})
# fsspec file caching and loop settings do not apply to direct byte-range requests.
_COMMON_OPTIONS = {
    "anon",
    "endpoint_url",
    "client_kwargs",
    "asynchronous",
    "loop",
    "skip_instance_cache",
    "default_block_size",
    "default_cache_type",
    "default_fill_cache",
}
_S3_OPTIONS = {
    "key",
    "secret",
    "token",
    "region_name",
    "requester_pays",
    "s3_additional_kwargs",
    "config_kwargs",
    "use_ssl",
}
_S3_CLIENT_OPTIONS = {
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "region_name",
    "use_ssl",
    "verify",
}
_AZURE_OPTIONS = {"account_name", "account_key", "tenant_id", "client_id", "client_secret", "sas_token", "use_emulator"}

_S3_ADDITIONAL_KEY_MAP: dict[str, str] = {
    "ServerSideEncryption": "server_side_encryption",
    "SSEKMSKeyId": "sse_kms_key_id",
}

_OBSTORE_PID = os.getpid()
_loop_lock = threading.Lock()
_obstore_loop: asyncio.AbstractEventLoop | None = None


def _check_obstore_process() -> None:
    """A fresh asyncio loop alone cannot restart obstore's inherited Rust worker threads."""
    if os.getpid() != _OBSTORE_PID:
        msg = "Cannot reuse obstore after fork; use spawn for direct I/O."
        raise _ForkedObstoreError(msg)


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


def warn_unsharded_obstore_fallback(operation: str, fallback: str) -> None:
    """Log the standard warning when ``client='obstore'`` falls back on an unsharded array."""
    logger.warning(
        "Experimental 'obstore' %s is unsupported for unsharded arrays; falling back to standard %s.",
        operation,
        fallback,
    )


def validate_obstore_client(client: object) -> None:
    """Validate an optional ``client`` selector and ensure ``obstore`` is installed when requested.

    Delegates to :func:`require_obstore` when ``client == "obstore"`` (raising ``ImportError`` if
    the optional dependency is missing).

    Args:
        client: Requested storage client (``None`` or ``"obstore"``).

    Raises:
        ValueError: If ``client`` is neither ``None`` nor ``"obstore"``.
    """
    if client is not None and client != OBSTORE_CLIENT:
        msg = f"Unsupported client {client!r}. Expected None or {OBSTORE_CLIENT!r}."
        raise ValueError(msg)
    if client == OBSTORE_CLIENT:
        require_obstore()


def get_obstore_loop() -> asyncio.AbstractEventLoop:
    """Return a lazily-started daemon asyncio loop dedicated to ``obstore`` async I/O."""
    global _obstore_loop  # noqa: PLW0603
    _check_obstore_process()
    if _obstore_loop is not None and _obstore_loop.is_running():
        return _obstore_loop

    with _loop_lock:
        if _obstore_loop is None or not _obstore_loop.is_running():
            _obstore_loop = start_async_loop("obstore")
        return _obstore_loop


def _check_options(options: dict[str, Any], allowed: set[str], label: str) -> None:
    """Decline configurations we cannot faithfully translate, without logging values."""
    unsupported = options.keys() - allowed
    if unsupported:
        msg = f"Unsupported fsspec {label} options for obstore: {sorted(unsupported)}."
        raise TypeError(msg)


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
            continue
        if key == "RequestPayer":
            if val:
                config["request_payer"] = True
            continue
        msg = f"fsspec S3 s3_additional_kwargs option {key!r} is not supported by obstore."
        raise TypeError(msg)


def _s3_max_retries(retries: object) -> int:
    """Botocore Config.max_attempts excludes the first request; total_max_attempts includes it."""
    if isinstance(retries, dict):
        _check_options(retries, {"mode", "max_attempts", "total_max_attempts"}, "S3 retries")
        if "total_max_attempts" in retries:
            total = retries["total_max_attempts"]
            if isinstance(total, int) and total >= 1:
                return total - 1
        else:
            limit = retries.get("max_attempts")
            if isinstance(limit, int) and limit >= 0:
                return limit
    msg = "Unsupported S3 config_kwargs retries."
    raise TypeError(msg)


def _apply_s3_config_kwargs(options: object, config: dict[str, Any], client: dict[str, Any]) -> None:
    """Preserve S3 addressing and request budgets while using obstore's own retry policy."""
    if not options:
        return
    if not isinstance(options, dict):
        msg = "Expected a dictionary of S3 config_kwargs."
        raise TypeError(msg)
    # aiobotocore's max_pool_connections limits active requests, not just idle connections.
    allowed = {"signature_version", "s3", "connect_timeout", "read_timeout", "retries"}
    _check_options(options, allowed, "config_kwargs")
    if "signature_version" in options:
        if str(options["signature_version"]).lower() != "unsigned":
            msg = "Unsupported S3 config_kwargs signature_version."
            raise TypeError(msg)
        config["skip_signature"] = True
    if s3 := options.get("s3"):
        if (
            not isinstance(s3, dict)
            or set(s3) != {"addressing_style"}
            or s3["addressing_style"] not in ("path", "virtual")
        ):
            msg = "Unsupported S3 config_kwargs addressing options."
            raise TypeError(msg)
        config["virtual_hosted_style_request"] = s3["addressing_style"] == "virtual"
    for key, target in (("connect_timeout", "connect_timeout"), ("read_timeout", "timeout")):
        if key in options:
            if options[key] is None:
                msg = f"Disabling S3 {key} is not supported by obstore."
                raise TypeError(msg)
            client[target] = f"{options[key]}s"
    if retries := options.get("retries"):
        config["retry_config"] = {"max_retries": _s3_max_retries(retries)}


def _translate_s3_options(
    storage_options: dict[str, Any],
    client_opts: dict[str, Any],
    config: dict[str, Any],
    client_options: dict[str, Any],
) -> None:
    """Translate fsspec ``s3fs`` options into ``obstore`` S3 config and client options."""
    if storage_options.get("use_ssl") is False or client_opts.get("use_ssl") is False:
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

    for fsspec_key, client_key, obstore_key in (
        ("key", "aws_access_key_id", "access_key_id"),
        ("secret", "aws_secret_access_key", "secret_access_key"),
    ):
        val = storage_options.get(fsspec_key) or client_opts.get(client_key)
        if val:
            config[obstore_key] = str(val)
    if storage_options.get("requester_pays"):
        config["request_payer"] = True

    token = storage_options.get("token")
    if token is None:
        token = client_opts.get("aws_session_token")
    if token is not None:
        if not isinstance(token, str):
            msg = f"Unsupported S3 token type for obstore: {type(token).__name__}."
            raise TypeError(msg)
        if token:
            config["session_token"] = token

    _apply_s3_additional_kwargs(storage_options.get("s3_additional_kwargs"), config)
    _apply_s3_config_kwargs(storage_options.get("config_kwargs"), config, client_options)


def _translate_gcs_token(token: object, config: dict[str, Any]) -> None:
    if token is None or token == "google_default":  # noqa: S105
        return
    if token == "anon":  # noqa: S105
        config["skip_signature"] = True
    elif isinstance(token, dict):
        config["service_account_key"] = json.dumps(token)
    elif isinstance(token, str) and token not in ("cloud", "cache", "browser"):
        config["service_account"] = token
    else:
        msg = "Unsupported GCS token for obstore."
        raise TypeError(msg)


def _store_options(scheme: str, storage_options: dict[str, Any]) -> dict[str, Any]:
    """Translate common fsspec storage options to ``obstore.store.from_url`` config & client options."""
    storage_options = {key: value for key, value in storage_options.items() if value is not None}
    if not storage_options:
        return {}
    client_opts = storage_options.get("client_kwargs") or {}
    if not isinstance(client_opts, dict):
        msg = "Expected a dictionary of fsspec client_kwargs."
        raise TypeError(msg)
    allowed = {"endpoint_url"}
    if scheme in _S3_SCHEMES:
        allowed.update(_S3_CLIENT_OPTIONS)
    _check_options(client_opts, allowed, "client_kwargs")

    config: dict[str, Any] = {}
    client_options: dict[str, Any] = {}
    endpoint = storage_options.get("endpoint_url") or client_opts.get("endpoint_url")
    if endpoint:
        config["base_url" if scheme in _GCS_SCHEMES else "endpoint"] = str(endpoint)
        if str(endpoint).lower().startswith("http://"):
            client_options["allow_http"] = True
    if storage_options.get("anon"):
        config["skip_signature"] = True

    if scheme in _S3_SCHEMES:
        _check_options(storage_options, _COMMON_OPTIONS | _S3_OPTIONS, scheme)
        _translate_s3_options(storage_options, client_opts, config, client_options)
    elif scheme in _GCS_SCHEMES:
        _check_options(storage_options, _COMMON_OPTIONS | {"token"}, scheme)
        _translate_gcs_token(storage_options.get("token"), config)
    elif scheme in _AZURE_SCHEMES:
        _check_options(storage_options, _COMMON_OPTIONS | _AZURE_OPTIONS, scheme)
        for key in _AZURE_OPTIONS:
            if value := storage_options.get(key):
                config["sas_key" if key == "sas_token" else key] = value
    if client_options:
        config["client_options"] = client_options
    return config


def _store_for_path(fs: AbstractFileSystem, path: str, *, mkdir: bool) -> ObjectStore:
    """Construct the same store for a SEG-Y input directory or a Zarr root."""
    raw_proto = fs.protocol
    protocols = (raw_proto,) if isinstance(raw_proto, str) else tuple(raw_proto)
    if "file" in protocols or "local" in protocols:
        return obstore_store.LocalStore(prefix=path, mkdir=mkdir)
    if "memory" in protocols:
        msg = "fsspec MemoryFileSystem cannot be shared with obstore; use Zarr ObjectStore(MemoryStore()) instead."
        raise TypeError(msg)

    if _GCS_SCHEMES.intersection(protocols):
        scheme = "gs"
    elif _S3_SCHEMES.intersection(protocols):
        scheme = "s3"
    elif _AZURE_SCHEMES.intersection(protocols):
        scheme = "abfs"
    else:
        msg = f"Unsupported fsspec protocol for direct obstore I/O: {raw_proto!r}."
        raise TypeError(msg)

    encoded_path = quote(path.lstrip("/"), safe="/:@")
    url = f"{scheme}://{encoded_path}"
    options = getattr(fs, "storage_options", None)
    if not isinstance(options, dict):
        msg = f"Cannot determine storage options for {scheme} filesystem."
        raise TypeError(msg)
    return obstore_store.from_url(url, **_store_options(scheme, options))


def open_range_reader(fs: AbstractFileSystem, path: str) -> Callable[[list[int], list[int]], list[Bytes]] | None:
    """Bind one reusable, buffer-returning reader to a SEG-Y file for the worker lifetime."""
    require_obstore()
    parent, _, name = path.rpartition("/")
    try:
        _check_obstore_process()
        store = _store_for_path(fs, parent or str(Path(path).parent), mkdir=False)
    except OBSTORE_ERRORS as exc:
        logger.warning("Could not initialize obstore SEG-Y reader (%s); falling back to fsspec.", exc)
        return None

    async def read_contiguous(starts: list[int], ends: list[int]) -> list[Bytes]:
        requests = (obstore.get_range_async(store, name, start=a, end=b) for a, b in zip(starts, ends, strict=True))
        return list(await asyncio.gather(*requests))

    def read(starts: list[int], ends: list[int]) -> list[Bytes]:
        _check_obstore_process()
        if len(starts) == 1:
            return [obstore.get_range(store, name, start=starts[0], end=ends[0])]
        # Even coalesce=0 can merge adjacent requests. Preserve the planner's
        # parallel ~8 MiB splits for contiguous scans; scattered runs can number
        # in the thousands, so leave their scheduling to Rust.
        if starts[1:] == ends[:-1]:
            return asyncio.run_coroutine_threadsafe(read_contiguous(starts, ends), get_obstore_loop()).result()
        return obstore.get_ranges(store, name, starts=starts, ends=ends, coalesce=0)

    return read


def resolve_obstore(store_path: StorePath, *, mkdir: bool = True) -> tuple[ObjectStore, str]:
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
    _check_obstore_process()
    store = store_path.store
    prefix = store_path.path.strip("/")

    if isinstance(store, ZarrObjectStore):
        return store.store, prefix
    if isinstance(store, ZarrLocalStore):
        return obstore_store.LocalStore(prefix=store.root, mkdir=mkdir), prefix
    if isinstance(store, ZarrFsspecStore):
        return _store_for_path(store.fs, store.path, mkdir=mkdir), prefix

    msg = (
        "Sharded streaming operations require an obstore-compatible Zarr store "
        f"(LocalStore, FsspecStore, or ObjectStore), got {type(store).__name__}."
    )
    raise TypeError(msg)
