"""Offline checks for native obstore storage selection."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

import pytest
from upath import UPath
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.ingestion.segy.pipeline import _resolve_output_path
from mdio.segy._obstore import resolve_mdio_store

obstore_store = pytest.importorskip("obstore.store")


def test_import_does_not_load_obstore() -> None:
    """Importing MDIO does not eagerly import or initialize obstore."""
    code = "import sys, mdio; from mdio.segy import _obstore; print('obstore' in sys.modules)"
    output = subprocess.check_output([sys.executable, "-c", code], text=True)  # noqa: S603
    assert output.strip() == "False"


def test_native_store_options_and_overwrite_check() -> None:
    """Reads and writes use the same native options, including the overwrite check."""
    options = {"region": "us-west-2", "client_options": {"timeout": "30s"}, "retry_config": {"max_retries": 4}}
    path = UPath("s3://bucket/survey#1?.mdio", **options)
    native = obstore_store.MemoryStore()
    with patch.object(obstore_store, "from_url", return_value=native) as from_url:
        output = _resolve_output_path(path, overwrite=False, use_obstore=True)
        from_url.assert_called_once_with("s3://bucket/survey%231%3F.mdio", **options)
        assert isinstance(output, ZarrObjectStore)
        assert output.store is native
        native.put("zarr.json", b"{}")
        with pytest.raises(FileExistsError, match="overwrite=True"):
            _resolve_output_path(path, overwrite=False, use_obstore=True)

        from_url.reset_mock()
        source = resolve_mdio_store(path, read_only=True)
        from_url.assert_called_once_with("s3://bucket/survey%231%3F.mdio", **options)
        assert isinstance(source, ZarrObjectStore)
        assert source.read_only
        assert source.store is native
