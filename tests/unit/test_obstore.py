"""Offline tests for the fsspec options shared by SEG-Y inputs and Zarr stores."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from mdio.segy import _obstore
from mdio.segy._obstore_options import UnsupportedObstoreConfigError
from mdio.segy._obstore_options import store_options

if TYPE_CHECKING:
    from pathlib import Path

obstore_store = pytest.importorskip("obstore.store")


def test_forked_child_declines_inherited_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid both the parent's asyncio loop and obstore's inherited native runtime."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", -1)
    with pytest.raises(RuntimeError, match="after fork"):
        _obstore.get_obstore_loop()
    assert _obstore.open_range_reader(Mock(), "bucket/input.sgy") is None


def test_import_does_not_poison_fork_pid() -> None:
    """Inspect a clean interpreter before pytest or a prior test can initialize obstore."""
    code = "import sys, mdio; from mdio.segy import _obstore; print('obstore' in sys.modules, _obstore._OBSTORE_PID)"
    output = subprocess.check_output([sys.executable, "-c", code], text=True)  # noqa: S603
    assert output.strip() == "False None"


def test_client_kwargs_none_and_precedence() -> None:
    """None values in client_kwargs are ignored and top-level storage_options take precedence."""
    options = {
        "region_name": "us-west-2",
        "client_kwargs": {"region_name": "us-east-1", "proxies": None},
    }
    assert store_options("s3", options) == {"region": "us-west-2"}


def test_local_range_reader_uses_path_name(tmp_path: Path) -> None:
    """Local filesystems split parent and file name via pathlib rather than POSIX rpartition."""
    fs = Mock(protocol=("file", "local"))
    with patch.object(obstore_store, "LocalStore") as mock_local:
        reader = _obstore.open_range_reader(fs, f"{tmp_path}/sub/input.sgy")
    assert reader is not None
    mock_local.assert_called_once_with(prefix=str(tmp_path / "sub"), mkdir=False)


def test_remote_path_without_parent_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A remote path lacking a parent prefix declines obstore without pinning _OBSTORE_PID."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", None)
    fs = Mock(protocol="s3", storage_options={})
    assert _obstore.open_range_reader(fs, "input.sgy") is None
    assert _obstore._OBSTORE_PID is None


def test_unsupported_option_does_not_pin_obstore_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported fsspec options fail validation before pinning _OBSTORE_PID."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", None)
    fs = Mock(protocol="s3", storage_options={"profile": "custom"})
    assert _obstore.open_range_reader(fs, "bucket/input.sgy") is None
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


def test_s3_range_reader_options() -> None:
    """The cloud benchmark's fsspec tuning must not inadvertently disable direct reads."""
    options = {
        "default_block_size": 5 * 1024**2,
        "default_cache_type": "none",
        "default_fill_cache": False,
        "profile": None,
        "config_kwargs": {
            "retries": {"mode": "adaptive", "max_attempts": 12},
            "connect_timeout": 5,
            "read_timeout": 30,
        },
    }
    with patch.object(obstore_store, "from_url") as open_store:
        reader = _obstore.open_range_reader(Mock(protocol="s3", storage_options=options), "bucket/input/file.sgy")
    assert reader is not None
    open_store.assert_called_once_with(
        "s3://bucket/input",
        client_options={"connect_timeout": "5s", "timeout": "30s"},
        retry_config={"max_retries": 12},
    )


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


def test_missing_storage_options_fall_back(caplog: pytest.LogCaptureFixture) -> None:
    """A wrapped filesystem with unknown settings must not silently use default credentials."""
    fs = Mock(spec=["protocol"], protocol="s3")
    assert _obstore.open_range_reader(fs, "bucket/input.sgy") is None
    assert "Cannot determine storage options" in caplog.text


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
def test_unsupported_options_fall_back(
    protocol: str, options: dict[str, object], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Never silently drop an unsupported storage setting or expose its value in logs."""
    fs = Mock(protocol=protocol, storage_options=options)
    with pytest.raises(UnsupportedObstoreConfigError, match=reason):
        _obstore._classify_fsspec_store(fs, "bucket")
    assert _obstore.open_range_reader(fs, "bucket/input.sgy") is None
    assert "falling back to fsspec" in caplog.text
    assert "custom" not in caplog.text
