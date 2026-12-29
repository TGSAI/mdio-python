"""Offline checks for native obstore storage selection."""

from __future__ import annotations

import subprocess
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import zarr
from upath import UPath
from zarr.storage import ObjectStore as ZarrObjectStore

from mdio.ingestion.segy.pipeline import _resolve_output_path
from mdio.segy import _chunk_reader
from mdio.segy._obstore import resolve_mdio_store
from mdio.segy._shard_layout import ChunkCodecSpec
from mdio.segy._shard_layout import ChunkLayout

obstore_store = pytest.importorskip("obstore.store")


def test_import_does_not_load_obstore() -> None:
    """Importing MDIO does not eagerly import or initialize obstore."""
    code = "import sys, mdio; from mdio.segy import _obstore; print('obstore' in sys.modules)"
    output = subprocess.check_output([sys.executable, "-c", code], text=True)  # noqa: S603
    assert output.strip() == "False"


def test_native_store_options_and_overwrite_check() -> None:
    """Reads and writes use the same native options, including the overwrite check."""
    options: dict[str, Any] = {
        "region": "us-west-2",
        "client_options": {"timeout": "30s"},
        "retry_config": {"max_retries": 4},
    }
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


def test_chunk_column_prefetch_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native reads respect key encoding and refill a bounded window past a missing chunk."""
    data = np.arange(16, dtype=np.float32).reshape(2, 8)
    data[:, 2:4] = -1
    array = zarr.create_array(
        store=ZarrObjectStore(obstore_store.MemoryStore()),
        name="survey/amplitude",
        data=data,
        chunks=(2, 2),
        fill_value=-1,
        zarr_format=3,
        chunk_key_encoding={"name": "default", "configuration": {"separator": "."}},
        config={"write_empty_chunks": False},
    )
    spec = ChunkCodecSpec.for_export(array)
    assert spec is not None
    layout = ChunkLayout.open_for_export(array, spec.geometry)
    monkeypatch.setattr(_chunk_reader, "CHUNK_READ_BUFFER_BYTES", 32)  # Two float32 2x2 chunks.
    with patch.object(ChunkLayout, "chunk_path", wraps=layout.chunk_path) as key:
        chunks = _chunk_reader.iter_chunk_column(layout, (0,), 8)
        first = next(chunks)
        assert key.call_count == 2
        blocks = [first, *chunks]
    assert [start for start, _ in blocks] == [0, 4, 6]
    for start, raw in blocks:
        np.testing.assert_array_equal(layout.decode_chunk(raw), data[:, start : start + 2])
