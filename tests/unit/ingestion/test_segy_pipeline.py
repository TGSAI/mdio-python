"""Unit tests for the slim ingestion pipeline helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import fsspec
import fsspec.config
import pytest
import zarr
from segy import SegyFile
from segy.config import SegyFileSettings
from upath import UPath

from mdio.builder.template_registry import TemplateRegistry
from mdio.converters.segy import segy_to_mdio
from mdio.ingestion.schema import DimensionSpec
from mdio.ingestion.schema import ResolvedSchema
from mdio.ingestion.segy import pipeline
from mdio.ingestion.segy.raw_headers import build_raw_header_variables
from mdio.segy import _obstore
from mdio.segy import file as segy_file_mod
from mdio.segy.exceptions import GridOverrideMissingParameterError
from tests.unit.testing_helpers import write_test_segy

if TYPE_CHECKING:
    from pathlib import Path


def _schema(dimensions: list[DimensionSpec]) -> ResolvedSchema:
    return ResolvedSchema(
        name="Toy",
        dimensions=dimensions,
        coordinates=[],
        chunk_shape=tuple(2 for _ in dimensions),
    )


class TestResolveOutputPath:
    """Tests for ``_resolve_output_path`` overwrite enforcement."""

    def test_returns_path_when_absent(self, tmp_path) -> None:  # noqa: ANN001
        """A non-existent location is returned normalized."""
        target = tmp_path / "out.mdio"
        result = pipeline._resolve_output_path(str(target), overwrite=False)
        assert result.as_posix().endswith("out.mdio")

    def test_raises_when_exists_without_overwrite(self, tmp_path) -> None:  # noqa: ANN001
        """An existing location without overwrite raises FileExistsError."""
        target = tmp_path / "out.mdio"
        target.mkdir()
        with pytest.raises(FileExistsError, match="overwrite=True"):
            pipeline._resolve_output_path(str(target), overwrite=False)

    def test_allows_existing_with_overwrite(self, tmp_path) -> None:  # noqa: ANN001
        """An existing location with overwrite is allowed."""
        target = tmp_path / "out.mdio"
        target.mkdir()
        result = pipeline._resolve_output_path(str(target), overwrite=True)
        assert result.as_posix().endswith("out.mdio")


class TestVerifyCalculatedDimensions:
    """Tests for ``_verify_calculated_dimensions``."""

    def test_passes_when_calculated_dim_present(self) -> None:
        """No error when every calculated dim was produced."""
        schema = _schema(
            [
                DimensionSpec(name="receiver", is_spatial=True),
                DimensionSpec(name="shot_index", is_spatial=True, is_calculated=True),
                DimensionSpec(name="time", is_spatial=False),
            ]
        )
        produced = [SimpleNamespace(name=n) for n in ("receiver", "shot_index", "time")]
        pipeline._verify_calculated_dimensions(schema, produced, "Toy")

    def test_raises_when_calculated_dim_missing(self) -> None:
        """A missing calculated dim raises a descriptive ValueError."""
        schema = _schema(
            [
                DimensionSpec(name="receiver", is_spatial=True),
                DimensionSpec(name="shot_index", is_spatial=True, is_calculated=True),
                DimensionSpec(name="time", is_spatial=False),
            ]
        )
        produced = [SimpleNamespace(name=n) for n in ("receiver", "time")]
        with pytest.raises(ValueError, match="shot_index"):
            pipeline._verify_calculated_dimensions(schema, produced, "Toy")


class TestGridOverrideValidationThroughPublicApi:
    """The public ``segy_to_mdio`` must reject bad override/template pairings.

    These exercise the shipped entry point (not a private helper) so the guards cannot
    silently drop out of the pipeline again. Validation runs before any file IO, so the
    dummy paths and ``segy_spec`` are never dereferenced.
    """

    def test_auto_shot_wrap_with_non_streamer_template_raises(self) -> None:
        """``AutoShotWrap`` is streamer-only; an OBN template must raise TypeError."""
        with pytest.raises(TypeError, match="auto_shot_wrap only supports"):
            segy_to_mdio(
                segy_spec=None,
                mdio_template=TemplateRegistry().get("ObnReceiverGathers3D"),
                input_path="in.segy",
                output_path="out.mdio",
                grid_overrides={"AutoShotWrap": True},
            )

    def test_calculate_shot_index_with_non_obn_template_raises(self) -> None:
        """``CalculateShotIndex`` is OBN-only; a streamer template must raise TypeError."""
        with pytest.raises(TypeError, match="calculate_shot_index only supports"):
            segy_to_mdio(
                segy_spec=None,
                mdio_template=TemplateRegistry().get("StreamerFieldRecords3D"),
                input_path="in.segy",
                output_path="out.mdio",
                grid_overrides={"CalculateShotIndex": True},
            )

    def test_non_binned_without_parameters_raises(self) -> None:
        """``NonBinned`` without ``chunksize``/``non_binned_dims`` must raise before IO."""
        with pytest.raises(GridOverrideMissingParameterError, match="chunksize"):
            segy_to_mdio(
                segy_spec=None,
                mdio_template=TemplateRegistry().get("ObnReceiverGathers3D"),
                input_path="in.segy",
                output_path="out.mdio",
                grid_overrides={"NonBinned": True},
            )


class TestBuildRawHeaderVariables:
    """Tests for the isolated experimental raw-headers feature."""

    def test_disabled_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With the feature flag off, no extra variables are produced."""
        monkeypatch.delenv("MDIO__IMPORT__RAW_HEADERS", raising=False)
        schema = _schema(
            [
                DimensionSpec(name="inline", is_spatial=True),
                DimensionSpec(name="crossline", is_spatial=True),
                DimensionSpec(name="time", is_spatial=False),
            ]
        )
        assert build_raw_header_variables(schema, sizes=(10, 25, 32)) == []

    def test_resolves_minus_one_spatial_chunk_when_sizes_given(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Spatial ``-1`` chunk extents resolve cleanly against ``sizes`` when raw headers are enabled."""
        monkeypatch.setenv("MDIO__IMPORT__RAW_HEADERS", "true")
        schema = ResolvedSchema(
            name="Toy",
            dimensions=[
                DimensionSpec(name="inline", is_spatial=True),
                DimensionSpec(name="crossline", is_spatial=True),
                DimensionSpec(name="time", is_spatial=False),
            ],
            coordinates=[],
            chunk_shape=(1, -1, 16),
        )
        with zarr.config.set({"default_zarr_format": 3}):
            extra = build_raw_header_variables(schema, sizes=(10, 25, 32))
        assert len(extra) == 1
        assert extra[0]["metadata"].chunk_grid.configuration.chunk_shape == (1, 25)


class TestIngestSchemaValidation:
    """Fail-fast validation before scanning SEG-Y headers."""

    def test_rejects_zarr_v2_with_sharding_before_io(self) -> None:
        """Sharding under Zarr v2 raises immediately without touching the SEG-Y file."""
        schema = _schema(
            [
                DimensionSpec(name="inline", is_spatial=True),
                DimensionSpec(name="crossline", is_spatial=True),
                DimensionSpec(name="time", is_spatial=False),
            ]
        ).model_copy(update={"shard_shape": (4, 4, 4)})
        with zarr.config.set({"default_zarr_format": 2}), pytest.raises(ValueError, match="Zarr v3 sharding"):
            pipeline._validate_ingest_schema(schema, use_obstore=False)

    def test_warns_and_downgrades_obstore_on_unsharded_schema(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Requesting ``client='obstore'`` on an unsharded schema warns early and downgrades."""
        schema = _schema(
            [
                DimensionSpec(name="inline", is_spatial=True),
                DimensionSpec(name="time", is_spatial=False),
            ]
        )
        with caplog.at_level("WARNING", logger="mdio.segy._obstore"):
            effective = pipeline._validate_ingest_schema(schema, use_obstore=True)
        assert effective is False
        assert "unsharded" in caplog.text


class TestResolveSegyInputSettings:
    """Tests for ``_resolve_segy_input_settings`` backend selection and fallback."""

    def test_disabled_uses_explicit_fsspec_even_when_env_requests_obstore(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Explicit ``storage_backend='fsspec'`` prevents ``SEGY_STORAGE_BACKEND`` from overriding MDIO."""
        monkeypatch.setenv("SEGY_STORAGE_BACKEND", "obstore")
        input_path = UPath("s3://bucket/dir/in.sgy", anon=True)
        url, settings = pipeline._resolve_segy_input_settings(input_path, use_obstore=False)
        assert url == "s3://bucket/dir/in.sgy"
        assert settings.storage_backend == "fsspec"
        assert settings.storage_options == {"anon": True}

    @pytest.mark.parametrize(
        ("input_path", "expected_url", "expected_options"),
        [
            (UPath("/data/dir/file#1?.sgy"), "/data/dir/file#1?.sgy", {}),
            (UPath("file:///data/dir/file#1?.sgy"), "/data/dir/file#1?.sgy", {}),
            (UPath("local:///data/dir/file.sgy"), "/data/dir/file.sgy", {}),
            (
                UPath("s3a://bucket/dir/file#1?.sgy", anon=True, region_name="us-west-2"),
                "s3://bucket/dir/file%231%3F.sgy",
                {"skip_signature": True, "region": "us-west-2"},
            ),
            (
                UPath("gcs://bucket/dir/file name.sgy", token="/sa.json"),  # noqa: S106
                "gs://bucket/dir/file%20name.sgy",
                {"service_account": "/sa.json"},
            ),
            (
                UPath("abfss://container/dir/file.sgy", account_name="acct", sas_token="sv=2024"),  # noqa: S106
                "abfs://container/dir/file.sgy",
                {"account_name": "acct", "sas_key": "sv=2024"},
            ),
        ],
    )
    def test_resolves_local_and_cloud_obstore_inputs(
        self,
        input_path: UPath,
        expected_url: str,
        expected_options: dict[str, object],
    ) -> None:
        """Eligible local and cloud inputs resolve to canonical obstore URLs and translated options."""
        pytest.importorskip("obstore")
        url, settings = pipeline._resolve_segy_input_settings(input_path, use_obstore=True)
        assert url == expected_url
        assert settings.storage_backend == "obstore"
        assert settings.storage_options == expected_options

    @pytest.mark.parametrize(
        "input_path",
        [
            UPath("/data/in.sgy", custom_opt="super-secret"),
            UPath("s3://bucket/"),
            UPath("s3://bucket/dir//file.sgy"),
            UPath("s3://bucket/dir/./file.sgy"),
            UPath("s3://bucket/dir/../file.sgy"),
            UPath("s3://user:super-secret@bucket/"),
            UPath("s3://bucket/in.sgy", profile="super-secret"),
            UPath("memory://bucket/in.sgy"),
            UPath("http://example.com/in.sgy"),
        ],
    )
    def test_unsupported_input_warns_and_falls_back_to_explicit_fsspec(
        self,
        input_path: UPath,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Unsupported inputs warn without exposing option values or userinfo and preserve explicit fsspec settings."""
        pytest.importorskip("obstore")
        monkeypatch.setenv("SEGY_STORAGE_BACKEND", "obstore")
        with caplog.at_level("WARNING", logger="mdio.ingestion.segy.pipeline"):
            url, settings = pipeline._resolve_segy_input_settings(input_path, use_obstore=True)
        assert url == input_path.as_posix()
        assert settings.storage_backend == "fsspec"
        assert settings.storage_options == dict(input_path.storage_options)
        assert "falling back to fsspec" in caplog.text
        assert "super-secret" not in caplog.text

    def test_fsspec_env_config_is_translated_for_obstore(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``FSSPEC_*`` protocol defaults are translated into native obstore settings."""
        pytest.importorskip("obstore")
        monkeypatch.setenv("FSSPEC_S3_ENDPOINT_URL", "http://localhost:9000")
        monkeypatch.setenv("FSSPEC_S3_ANON", "true")
        fresh_conf: dict[str, dict[str, object]] = {}
        fsspec.config.set_conf_env(fresh_conf)
        monkeypatch.setattr(fsspec.config, "conf", fresh_conf)

        url, settings = pipeline._resolve_segy_input_settings(UPath("s3://bucket/dir/in.sgy"), use_obstore=True)
        assert url == "s3://bucket/dir/in.sgy"
        assert settings.storage_backend == "obstore"
        assert settings.storage_options == {
            "endpoint": "http://localhost:9000",
            "skip_signature": True,
            "client_options": {"allow_http": True},
        }

    def test_segy_storage_options_env_never_leaks_untranslated_into_obstore(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """``SEGY_STORAGE_OPTIONS`` is translated on S3 and triggers clean fallback on local paths."""
        pytest.importorskip("obstore")
        monkeypatch.setenv("SEGY_STORAGE_OPTIONS", '{"anon": true}')

        s3_url, s3_settings = pipeline._resolve_segy_input_settings(UPath("s3://bucket/dir/in.sgy"), use_obstore=True)
        assert s3_url == "s3://bucket/dir/in.sgy"
        assert s3_settings.storage_backend == "obstore"
        assert s3_settings.storage_options == {"skip_signature": True}
        assert "anon" not in s3_settings.storage_options

        with caplog.at_level("WARNING", logger="mdio.ingestion.segy.pipeline"):
            local_url, local_settings = pipeline._resolve_segy_input_settings(UPath("/data/in.sgy"), use_obstore=True)
        assert local_url == "/data/in.sgy"
        assert local_settings.storage_backend == "fsspec"
        assert local_settings.storage_options == {"anon": True}
        assert "falling back to fsspec" in caplog.text

    def test_forked_child_warns_and_falls_back_to_explicit_fsspec(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A forked child falls back to explicit fsspec with a warning."""
        pytest.importorskip("obstore")
        monkeypatch.setenv("SEGY_STORAGE_BACKEND", "obstore")
        monkeypatch.setattr(_obstore, "_OBSTORE_PID", -1)
        input_path = UPath("s3://bucket/in.sgy", anon=True)
        with caplog.at_level("WARNING", logger="mdio.ingestion.segy.pipeline"):
            url, settings = pipeline._resolve_segy_input_settings(input_path, use_obstore=True)
        assert url == "s3://bucket/in.sgy"
        assert settings.storage_backend == "fsspec"
        assert settings.storage_options == {"anon": True}
        assert "after fork" in caplog.text
        assert "falling back to fsspec" in caplog.text


class TestSegyFileWrapperObstoreGuard:
    """``SegyFileWrapper`` and ``get_segy_file_info`` never touch fsspec under obstore."""

    def test_obstore_backend_never_invokes_fsspec_or_storage_loop(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Opening a SEG-Y file with ``storage_backend='obstore'`` skips fsspec lookup and loop injection."""
        pytest.importorskip("obstore")
        segy_path = tmp_path / "native.sgy"
        spec = write_test_segy(segy_path, num_traces=4, num_samples=8)

        monkeypatch.setattr(
            fsspec,
            "get_filesystem_class",
            lambda *_args, **_kwargs: pytest.fail("Should not query fsspec under obstore"),
        )
        monkeypatch.setattr(
            segy_file_mod,
            "storage_loop",
            lambda *_args, **_kwargs: pytest.fail("Should not create fsspec storage_loop under obstore"),
        )
        monkeypatch.setattr(
            SegyFile,
            "fs",
            property(lambda _self: pytest.fail("Should not instantiate SegyFile.fs under obstore")),
        )

        info = segy_file_mod.get_segy_file_info(
            {
                "url": segy_path,
                "spec": spec,
                "settings": SegyFileSettings(storage_backend="obstore"),
                "header_overrides": None,
            }
        )
        assert info.num_traces == 4
        assert len(info.raw_binary_headers) == 400
