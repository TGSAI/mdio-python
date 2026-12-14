"""Shared ``obstore`` dependency gating, cloud option translation, and async loop management."""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from urllib.parse import quote

from zarr.storage import FsspecStore as ZarrFsspecStore
from zarr.storage import LocalStore as ZarrLocalStore
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.constants import OBSTORE_CLIENT
from mdio.segy.file import _stop_asyncio_loop

try:
    import obstore as obstore  # noqa: PLC0414 - explicit re-export for mypy strict mode
    import obstore.store as obstore_store

    OBSTORE_ERRORS: tuple[type[BaseException], ...] = (TypeError, obstore.exceptions.BaseError)
    _OBSTORE_AVAILABLE = True
except ImportError:
    obstore = None  # type: ignore[assignment]
    obstore_store = None  # type: ignore[assignment]
    OBSTORE_ERRORS = (TypeError,)
    _OBSTORE_AVAILABLE = False

if TYPE_CHECKING:
    from obstore.store import ObjectStore
    from zarr.storage import StorePath

logger = logging.getLogger(__name__)

_S3_SCHEMES = frozenset({"s3", "s3a"})
_GCS_SCHEMES = frozenset({"gs", "gcs"})
_AZURE_SCHEMES = frozenset({"az", "azure", "abfs", "abfss", "adl"})
_GCS_ADC_TOKENS = frozenset({"google_default", "cloud", "cache"})

_S3_ADDITIONAL_KEY_MAP: dict[str, str] = {
    "ServerSideEncryption": "server_side_encryption",
    "SSEKMSKeyId": "sse_kms_key_id",
}

_loop_lock = threading.Lock()
_obstore_loop: asyncio.AbstractEventLoop | None = None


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
        "Experimental 'obstore' %s is not yet supported for unsharded arrays "
        "(we are working on this implementation); falling back to standard %s.",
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
    if _obstore_loop is not None and _obstore_loop.is_running():
        return _obstore_loop

    with _loop_lock:
        if _obstore_loop is not None and _obstore_loop.is_running():
            return _obstore_loop
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _run() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(ready.set)
            loop.run_forever()

        thread = threading.Thread(
            target=_run,
            name=f"mdio-obstore-{os.getpid()}",
            daemon=True,
        )
        thread.start()
        ready.wait()
        atexit.register(_stop_asyncio_loop, loop, thread)
        _obstore_loop = loop
        return loop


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


def _reject_unsupported_options(options: dict[str, Any], label: str, keys: tuple[str, ...]) -> None:
    """Raise ``TypeError`` if ``options`` specifies any option unsupported by ``obstore``."""
    for key in keys:
        if options.get(key):
            msg = f"fsspec {label} storage option {key!r} is not supported by obstore."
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


def _apply_s3_config_kwargs(config_kwargs: object, config: dict[str, Any]) -> None:
    """Translate supported ``config_kwargs`` or raise ``TypeError`` on unsupported keys."""
    if not config_kwargs:
        return
    if not isinstance(config_kwargs, dict):
        msg = f"Unsupported config_kwargs type for obstore: {type(config_kwargs).__name__}."
        raise TypeError(msg)
    for key, val in config_kwargs.items():
        if key == "signature_version":
            if not (isinstance(val, str) and val.lower() == "unsigned"):
                msg = f"fsspec S3 config_kwargs signature_version={val!r} is not supported by obstore."
                raise TypeError(msg)
            config["skip_signature"] = True
            continue
        if key == "s3" and isinstance(val, dict):
            for s3_key, s3_val in val.items():
                if s3_key != "addressing_style" or s3_val not in ("virtual", "path"):
                    msg = f"fsspec S3 config_kwargs['s3'][{s3_key!r}]={s3_val!r} is not supported by obstore."
                    raise TypeError(msg)
                config["virtual_hosted_style_request"] = s3_val == "virtual"
            continue
        msg = f"fsspec S3 config_kwargs option {key!r} is not supported by obstore."
        raise TypeError(msg)


def _translate_s3_options(
    storage_options: dict[str, Any],
    client_opts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate fsspec ``s3fs`` options into ``obstore`` S3 config and client options."""
    _reject_unsupported_options(storage_options, "S3", ("profile", "session"))
    _reject_unsupported_options(client_opts, "S3 client_kwargs", ("config", "proxies"))

    config: dict[str, Any] = {}
    client_options: dict[str, Any] = {}

    _apply_endpoint_option(
        storage_options,
        client_opts,
        config=config,
        client_options=client_options,
        config_key="endpoint",
    )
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
    for fsspec_flag, obstore_flag in (("anon", "skip_signature"), ("requester_pays", "request_payer")):
        if storage_options.get(fsspec_flag):
            config[obstore_flag] = True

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
    _apply_s3_config_kwargs(storage_options.get("config_kwargs"), config)

    return config, client_options


def _translate_gcs_options(
    storage_options: dict[str, Any],
    client_opts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate fsspec ``gcsfs`` options into ``obstore`` GCS config and client options."""
    _reject_unsupported_options(storage_options, "GCS", ("requester_pays", "user_project"))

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
        elif isinstance(token, dict):
            config["service_account_key"] = json.dumps(token)
        elif isinstance(token, str):
            if token and token not in _GCS_ADC_TOKENS:
                config["service_account"] = token
        else:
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

    if _GCS_SCHEMES.intersection(protocols):
        scheme = "gs"
    elif _S3_SCHEMES.intersection(protocols):
        scheme = "s3"
    else:
        scheme = protocols[0]

    encoded_path = quote(store.path.lstrip("/"), safe="/:@")
    url = f"{scheme}://{encoded_path}"
    config, client_options = _fsspec_options_to_obstore_config(
        getattr(store.fs, "storage_options", None),
        scheme=scheme,
    )
    if client_options:
        return cast("ObjectStore", obstore_store.from_url(url, client_options=client_options, **config))  # type: ignore[call-overload]
    return obstore_store.from_url(url, **config)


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
