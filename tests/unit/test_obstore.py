"""Offline tests for the fsspec options shared by SEG-Y inputs and Zarr stores."""

from __future__ import annotations

from unittest.mock import Mock
from unittest.mock import patch

import pytest

from mdio.segy import _obstore

obstore_store = pytest.importorskip("obstore.store")


def test_forked_child_declines_inherited_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid both the parent's asyncio loop and obstore's inherited native runtime."""
    monkeypatch.setattr(_obstore, "_OBSTORE_PID", -1)
    monkeypatch.setattr(_obstore, "_obstore_loop", Mock())
    with pytest.raises(RuntimeError, match="after fork"):
        _obstore.get_obstore_loop()
    assert _obstore.open_range_reader(Mock(), "bucket/input.sgy") is None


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
        _obstore._store_for_path(fs, "/bucket/survey#1?.mdio", mkdir=False)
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
    config = _obstore._store_options("s3", options)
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
        ("s3", {"config_kwargs": {"retries": {"total_max_attempts": 0}}}, "retries"),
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
    with pytest.raises(TypeError, match=reason):
        _obstore._store_for_path(fs, "bucket", mkdir=False)
    assert _obstore.open_range_reader(fs, "bucket/input.sgy") is None
    assert "falling back to fsspec" in caplog.text
    assert "custom" not in caplog.text
