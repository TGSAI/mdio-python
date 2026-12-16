"""Offline tests for the fsspec options shared by SEG-Y inputs and Zarr stores."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import Mock
from unittest.mock import patch

import fsspec.config
import pytest
from upath import UPath

from mdio.segy import _obstore
from mdio.segy._obstore_options import UnsupportedObstoreConfigError
from mdio.segy._obstore_options import store_options

obstore_store = pytest.importorskip("obstore.store")


def test_forked_child_declines_inherited_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid both the parent's asyncio loop and obstore's inherited native runtime."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", -1)
    with pytest.raises(RuntimeError, match="after fork"):
        _obstore.get_obstore_loop()
    with pytest.raises(UnsupportedObstoreConfigError, match="after fork"):
        _obstore.resolve_segy_obstore_input(UPath("s3://bucket/input.sgy"))


def test_after_fork_blocks_child_when_obstore_already_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A forked child rejects obstore even when the parent only imported it outside MDIO."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", None)
    monkeypatch.setattr(_obstore, "_FORKED_CHILD", False)
    assert "obstore" in sys.modules
    _obstore._after_fork()
    with pytest.raises(UnsupportedObstoreConfigError, match="after fork"):
        _obstore.resolve_segy_obstore_input(UPath("s3://bucket/input.sgy"))


def test_import_does_not_poison_fork_pid() -> None:
    """Inspect a clean interpreter before pytest or a prior test can initialize obstore."""
    code = (
        "import sys, mdio; from mdio.segy import _obstore; "
        "print('obstore' in sys.modules, _obstore._OBSTORE_PID, _obstore._FORKED_CHILD)"
    )
    output = subprocess.check_output([sys.executable, "-c", code], text=True)  # noqa: S603
    assert output.strip() == "False None False"


def test_client_kwargs_none_and_precedence() -> None:
    """None values in client_kwargs are ignored and top-level storage_options take precedence."""
    options = {
        "region_name": "us-west-2",
        "client_kwargs": {"region_name": "us-east-1", "proxies": None},
    }
    assert store_options("s3", options) == {"region": "us-west-2"}


@pytest.mark.parametrize(
    "bad_path",
    [
        "bucket",
        "bucket/",
        "bucket/dir/",
        "bucket//file.sgy",
        "bucket/dir//file.sgy",
        "bucket/dir/./file.sgy",
        "bucket/dir/../file.sgy",
        "bucket/.",
        "bucket/..",
        "/input.sgy",
        "input.sgy",
        "",
        "user:super-secret@bucket/",
    ],
)
def test_malformed_remote_object_path_rejected_without_pinning_pid(
    bad_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed remote SEG-Y paths fail validation before pinning _OBSTORE_PID and without leaking URLs."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", None)
    with pytest.raises(UnsupportedObstoreConfigError, match="bucket/container") as exc_info:
        _obstore._build_remote_store_spec("s3", bad_path, {}, require_object_key=True)
    assert "super-secret" not in str(exc_info.value)
    assert _obstore._OBSTORE_PID is None


def test_fsspec_config_defaults_merged_with_explicit_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """``FSSPEC_*`` config defaults are preserved and overridden by explicit ``storage_options``."""
    monkeypatch.setenv("FSSPEC_S3_ENDPOINT_URL", "http://localhost:9000")
    monkeypatch.setenv("FSSPEC_S3_ANON", "true")
    fresh_conf: dict[str, dict[str, object]] = {}
    fsspec.config.set_conf_env(fresh_conf)
    monkeypatch.setattr(fsspec.config, "conf", fresh_conf)

    url, translated = _obstore.resolve_segy_obstore_input(UPath("s3://bucket/dir/input.sgy"))
    assert url == "s3://bucket/dir/input.sgy"
    assert translated == {
        "endpoint": "http://localhost:9000",
        "skip_signature": True,
        "client_options": {"allow_http": True},
    }

    _, overridden = _obstore.resolve_segy_obstore_input(
        UPath("s3://bucket/dir/input.sgy", endpoint_url="https://override.example")
    )
    assert overridden == {
        "endpoint": "https://override.example",
        "skip_signature": True,
    }


def test_unsupported_option_does_not_pin_obstore_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported fsspec options fail validation before pinning _OBSTORE_PID."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", None)
    with pytest.raises(UnsupportedObstoreConfigError, match="profile"):
        _obstore.resolve_segy_obstore_input(UPath("s3://bucket/input.sgy", profile="custom"))
    assert _obstore._OBSTORE_PID is None


@pytest.mark.parametrize(
    ("protocol", "scheme", "options", "expected"),
    [
        (
            ("s3", "s3a"),
            "s3",
            {
                "anon": True,
                "requester_pays": True,
                "client_kwargs": {"endpoint_url": "http://localhost:9000", "region_name": "us-east-2", "verify": False},
            },
            {
                "endpoint": "http://localhost:9000",
                "region": "us-east-2",
                "skip_signature": True,
                "request_payer": True,
                "client_options": {"allow_http": True, "allow_invalid_certificates": True},
            },
        ),
        (
            "s3",
            "s3",
            {
                "client_kwargs": {
                    "aws_access_key_id": "key",
                    "aws_secret_access_key": "secret",
                    "aws_session_token": "tok",
                },
                "s3_additional_kwargs": {
                    "ServerSideEncryption": "aws:kms",
                    "SSEKMSKeyId": "alias/id",
                    "RequestPayer": "requester",
                },
                "config_kwargs": {"signature_version": "unsigned", "s3": {"addressing_style": "virtual"}},
            },
            {
                "access_key_id": "key",
                "secret_access_key": "secret",
                "session_token": "tok",
                "server_side_encryption": "aws:kms",
                "sse_kms_key_id": "alias/id",
                "request_payer": True,
                "skip_signature": True,
                "virtual_hosted_style_request": True,
            },
        ),
        (("gcs", "gs"), "gs", {"token": "/sa.json"}, {"service_account": "/sa.json"}),
        (
            "gcs",
            "gs",
            {"token": "google_default", "endpoint_url": "http://localhost:4443"},
            {"base_url": "http://localhost:4443", "client_options": {"allow_http": True}},
        ),
        (
            ("abfs", "abfss"),
            "abfs",
            {"account_name": "acct", "sas_token": "sv=2024", "use_emulator": True},
            {"account_name": "acct", "sas_key": "sv=2024", "use_emulator": True},
        ),
    ],
)
def test_cloud_store_options(
    protocol: str | tuple[str, ...], scheme: str, options: dict[str, object], expected: dict[str, object]
) -> None:
    """Use canonical protocols, escape path characters and retain supported options."""
    fs = Mock(protocol=protocol, storage_options=options)
    with patch.object(obstore_store, "from_url") as open_store:
        _obstore.open_store(_obstore._classify_fsspec_store(fs, "/bucket/survey#1?.mdio"), mkdir=False)
    open_store.assert_called_once_with(f"{scheme}://bucket/survey%231%3F.mdio", **expected)


def test_s3_segy_input_options() -> None:
    """The cloud benchmark's fsspec tuning must not inadvertently disable direct reads."""
    input_path = UPath(
        "s3://bucket/input/file.sgy",
        default_block_size=5 * 1024**2,
        default_cache_type="none",
        default_fill_cache=False,
        profile=None,
        config_kwargs={
            "retries": {"mode": "adaptive", "max_attempts": 12},
            "connect_timeout": 5,
            "read_timeout": 30,
        },
    )
    url, translated = _obstore.resolve_segy_obstore_input(input_path)
    assert url == "s3://bucket/input/file.sgy"
    assert translated == {
        "client_options": {"connect_timeout": "5s", "timeout": "30s"},
        "retry_config": {"max_retries": 12},
    }


@pytest.mark.parametrize(
    ("retries", "expected"),
    [({"max_attempts": 0}, 0), ({"max_attempts": 1}, 1), ({"total_max_attempts": 1, "max_attempts": 4}, 0)],
)
def test_s3_retry_budget(retries: dict[str, int], expected: int) -> None:
    """Exercise the real obstore constructor without making a network request."""
    options = {"config_kwargs": {"retries": retries}}
    config = store_options("s3", options)
    assert config["retry_config"] == {"max_retries": expected}
    obstore_store.from_url("s3://bucket", **config)


def test_missing_storage_options_rejected() -> None:
    """A wrapped filesystem with unknown settings must not silently use default credentials."""
    fs = Mock(spec=["protocol"], protocol="s3")
    with pytest.raises(UnsupportedObstoreConfigError, match="Cannot determine storage options"):
        _obstore._classify_fsspec_store(fs, "bucket")


@pytest.mark.parametrize(
    ("protocol", "options", "reason"),
    [
        ("s3", {"profile": "custom"}, "profile"),
        ("s3", {"s3_additional_kwargs": {"ACL": "private"}}, "ACL"),
        ("s3", {"config_kwargs": {"max_pool_connections": 50}}, "max_pool_connections"),
        ("s3", {"config_kwargs": {"read_timeout": None}}, "read_timeout"),
        ("s3", {"config_kwargs": {"connect_timeout": None}}, "connect_timeout"),
        ("s3", {"config_kwargs": {"read_timeout": True}}, "read_timeout"),
        ("s3", {"config_kwargs": {"connect_timeout": 0}}, "connect_timeout"),
        ("s3", {"config_kwargs": {"retries": {"total_max_attempts": 0}}}, "retries"),
        ("s3", {"config_kwargs": {"retries": {"max_attempts": True}}}, "retries"),
        ("s3", {"client_kwargs": {"proxies": {}}}, "proxies"),
        ("gs", {"requester_pays": True}, "requester_pays"),
        ("gs", {"token": "cloud"}, "GCS token"),
        ("gs", {"token": "cache"}, "GCS token"),
        ("az", {"connection_string": "custom"}, "connection_string"),
        ("memory", {}, "MemoryFileSystem"),
        ("unsupported", {}, "protocol"),
    ],
)
def test_unsupported_options_rejected_without_leaking_values(
    protocol: str, options: dict[str, object], reason: str
) -> None:
    """Never silently drop an unsupported storage setting or expose its value in errors."""
    fs = Mock(protocol=protocol, storage_options=options)
    with pytest.raises(UnsupportedObstoreConfigError, match=reason) as zarr_exc:
        _obstore._classify_fsspec_store(fs, "bucket")
    assert "custom" not in str(zarr_exc.value)
    with pytest.raises(UnsupportedObstoreConfigError, match=reason) as segy_exc:
        _obstore._build_remote_store_spec(protocol, "bucket/input.sgy", options, require_object_key=True)
    assert "custom" not in str(segy_exc.value)
