"""Translate fsspec cloud options without importing or initializing obstore."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeGuard

if TYPE_CHECKING:
    from collections.abc import Mapping


class UnsupportedObstoreConfigError(RuntimeError):
    """Raised when a store or fsspec option set cannot be faithfully translated to ``obstore``."""


CLOUD_PROTOCOLS = {
    "s3": ("s3", "s3a"),
    "gs": ("gs", "gcs"),
    "abfs": ("abfs", "az", "abfss", "azure", "adl"),
}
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


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_positive_timeout(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _check_options(options: dict[str, Any], allowed: set[str], label: str) -> None:
    """Decline configurations we cannot faithfully translate, without logging values."""
    unsupported = options.keys() - allowed
    if unsupported:
        msg = f"Unsupported fsspec {label} options for obstore: {sorted(unsupported)}."
        raise UnsupportedObstoreConfigError(msg)


def _apply_s3_additional_kwargs(additional: object, config: dict[str, Any]) -> None:
    """Translate supported ``s3_additional_kwargs`` or raise ``UnsupportedObstoreConfigError``."""
    if not additional:
        return
    if not isinstance(additional, dict):
        msg = f"Unsupported s3_additional_kwargs type for obstore: {type(additional).__name__}."
        raise UnsupportedObstoreConfigError(msg)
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
        raise UnsupportedObstoreConfigError(msg)


def _s3_max_retries(retries: object) -> int:
    """Botocore Config.max_attempts excludes the first request; total_max_attempts includes it."""
    if isinstance(retries, dict):
        _check_options(retries, {"mode", "max_attempts", "total_max_attempts"}, "S3 retries")
        if "total_max_attempts" in retries:
            total = retries["total_max_attempts"]
            if _is_non_bool_int(total) and total >= 1:
                return total - 1
        elif "max_attempts" in retries:
            limit = retries["max_attempts"]
            if _is_non_bool_int(limit) and limit >= 0:
                return limit
    msg = "Unsupported S3 config_kwargs retries."
    raise UnsupportedObstoreConfigError(msg)


def _apply_s3_config_kwargs(options: object, config: dict[str, Any], client: dict[str, Any]) -> None:
    """Preserve S3 addressing and request budgets while using obstore's own retry policy."""
    if not options:
        return
    if not isinstance(options, dict):
        msg = "Expected a dictionary of S3 config_kwargs."
        raise UnsupportedObstoreConfigError(msg)
    # aiobotocore's max_pool_connections limits active requests, not just idle connections.
    allowed = {"signature_version", "s3", "connect_timeout", "read_timeout", "retries"}
    _check_options(options, allowed, "config_kwargs")
    if "signature_version" in options:
        if str(options["signature_version"]).lower() != "unsigned":
            msg = "Unsupported S3 config_kwargs signature_version."
            raise UnsupportedObstoreConfigError(msg)
        config["skip_signature"] = True
    if s3 := options.get("s3"):
        if (
            not isinstance(s3, dict)
            or set(s3) != {"addressing_style"}
            or s3["addressing_style"] not in ("path", "virtual")
        ):
            msg = "Unsupported S3 config_kwargs addressing options."
            raise UnsupportedObstoreConfigError(msg)
        config["virtual_hosted_style_request"] = s3["addressing_style"] == "virtual"
    for key, target in (("connect_timeout", "connect_timeout"), ("read_timeout", "timeout")):
        if key in options:
            timeout = options[key]
            if timeout is None:
                msg = f"Disabling S3 {key} is not supported by obstore."
                raise UnsupportedObstoreConfigError(msg)
            if not _is_positive_timeout(timeout):
                msg = f"Unsupported S3 {key} value for obstore."
                raise UnsupportedObstoreConfigError(msg)
            client[target] = f"{timeout}s"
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
        raise UnsupportedObstoreConfigError(msg)

    # Top-level fsspec storage_options consistently take precedence over nested client_kwargs.
    for fsspec_key, client_key, obstore_key in (
        ("region_name", "region_name", "region"),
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
            raise UnsupportedObstoreConfigError(msg)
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
        raise UnsupportedObstoreConfigError(msg)


def store_options(scheme: str, storage_options: Mapping[str, Any]) -> dict[str, Any]:
    """Translate fsspec options to native store and client settings.

    Args:
        scheme: Cloud storage protocol.
        storage_options: Options from the fsspec filesystem.

    Returns:
        Keyword arguments for ``obstore.store.from_url``.

    Raises:
        UnsupportedObstoreConfigError: If options cannot be faithfully translated.
    """
    storage_options = {key: value for key, value in storage_options.items() if value is not None}
    if not storage_options:
        return {}
    raw_client_opts = storage_options.get("client_kwargs") or {}
    if not isinstance(raw_client_opts, dict):
        msg = "Expected a dictionary of fsspec client_kwargs."
        raise UnsupportedObstoreConfigError(msg)
    client_opts = {key: value for key, value in raw_client_opts.items() if value is not None}
    allowed = {"endpoint_url"}
    if scheme in CLOUD_PROTOCOLS["s3"]:
        allowed.update(_S3_CLIENT_OPTIONS)
    _check_options(client_opts, allowed, "client_kwargs")

    config: dict[str, Any] = {}
    client_options: dict[str, Any] = {}
    endpoint = storage_options.get("endpoint_url") or client_opts.get("endpoint_url")
    if endpoint:
        config["base_url" if scheme in CLOUD_PROTOCOLS["gs"] else "endpoint"] = str(endpoint)
        if str(endpoint).lower().startswith("http://"):
            client_options["allow_http"] = True
    if storage_options.get("anon"):
        config["skip_signature"] = True

    if scheme in CLOUD_PROTOCOLS["s3"]:
        _check_options(storage_options, _COMMON_OPTIONS | _S3_OPTIONS, scheme)
        _translate_s3_options(storage_options, client_opts, config, client_options)
    elif scheme in CLOUD_PROTOCOLS["gs"]:
        _check_options(storage_options, _COMMON_OPTIONS | {"token"}, scheme)
        _translate_gcs_token(storage_options.get("token"), config)
    elif scheme in CLOUD_PROTOCOLS["abfs"]:
        _check_options(storage_options, _COMMON_OPTIONS | _AZURE_OPTIONS, scheme)
        for key in _AZURE_OPTIONS:
            if value := storage_options.get(key):
                config["sas_key" if key == "sas_token" else key] = value
    if client_options:
        config["client_options"] = client_options
    return config
