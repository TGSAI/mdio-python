"""Unit tests for the v1.2 SchemaResolver."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mdio.builder.templates.seismic_2d_poststack import Seismic2DPostStackTemplate
from mdio.builder.templates.seismic_3d_cdp import Seismic3DCdpGathersTemplate
from mdio.builder.templates.seismic_3d_obn import Seismic3DObnReceiverGathersTemplate
from mdio.builder.templates.seismic_3d_streamer_shot import Seismic3DStreamerShotGathersTemplate
from mdio.ingestion.schema import DimensionSpec
from mdio.ingestion.schema import ResolvedSchema
from mdio.ingestion.schema.resolver import SchemaResolver
from mdio.ingestion.segy.index_strategies import IndexStrategyRegistry
from mdio.segy.geometry import GridOverrides

if TYPE_CHECKING:
    from mdio.builder.templates.base import AbstractDatasetTemplate


def _resolve_with_overrides(template: AbstractDatasetTemplate, overrides: GridOverrides) -> ResolvedSchema:
    """Resolve a template applying the schema effect the registry selects for ``overrides``."""
    effect = IndexStrategyRegistry().schema_effect(overrides)
    return SchemaResolver().resolve(template, effect)


class TestSchemaResolverNoOverrides:
    """Resolving a template without grid overrides mirrors the template layout."""

    def test_streamer_shot_template_basic(self) -> None:
        """A plain template resolves to its dimensions, vertical axis, and chunk shape."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        schema = SchemaResolver().resolve(template)

        assert schema.name == "StreamerShotGathers3D"
        assert [d.name for d in schema.dimensions] == ["shot_point", "cable", "channel", "time"]
        assert schema.dimensions[-1].is_spatial is False
        assert schema.dimensions[-1].is_calculated is False
        # Default chunk shape comes straight from the template.
        assert schema.chunk_shape == template.full_chunk_shape
        assert schema.shard_shape is None

    def test_template_shard_shape_copied_onto_schema(self) -> None:
        """A configured template shard shape is copied onto the resolved schema."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        template.full_shard_shape = (16, 2, 256, 4096)
        schema = SchemaResolver().resolve(template)

        assert schema.shard_shape == (16, 2, 256, 4096)

    def test_configured_chunk_override_is_shared_with_build_dataset(self) -> None:
        """Ingestion retains a subclass's placeholders while the build expands them."""

        class _ConfiguredTemplate(Seismic2DPostStackTemplate):
            @property
            def configured_chunk_shape(self) -> tuple[int, ...]:
                return (4, -1)

        template = _ConfiguredTemplate("time")
        resolver = SchemaResolver()
        assert resolver.resolve(template).chunk_shape == template.full_chunk_shape == (4, -1)

        dataset = template.build_dataset("custom", sizes=(8, 16))
        amp = next(v for v in dataset.variables if v.name == "amplitude")
        assert amp.metadata is not None
        assert amp.metadata.chunk_grid is not None
        assert amp.metadata.chunk_grid.configuration.chunk_shape == template.full_chunk_shape == (4, 16)
        assert resolver.resolve(template).chunk_shape == (4, -1)

    def test_full_axis_chunk_validation_ignores_build_history(self) -> None:
        """A concrete shard cannot pair with a full-axis chunk even when the previous size divides it."""
        template = Seismic2DPostStackTemplate("time")
        template.full_chunk_shape = (4, -1)
        template.full_shard_shape = (8, -1)
        resolver = SchemaResolver()
        schema = resolver.resolve(template)
        template.build_dataset("valid", sizes=(8, 8))

        assert resolver.resolve(template) == schema
        assert template.full_chunk_shape == (4, 8)

        template.full_shard_shape = (8, 16)
        with pytest.raises(ValueError, match="cannot use concrete extent"):
            resolver.resolve(template)
        with pytest.raises(ValueError, match="cannot use concrete extent"):
            template.build_dataset("invalid", sizes=(8, 8))

    def test_obn_template_marks_shot_index_as_calculated(self) -> None:
        """The OBN template's ``shot_index`` resolves as a calculated spatial dimension."""
        template = Seismic3DObnReceiverGathersTemplate(data_domain="time")
        schema = SchemaResolver().resolve(template)

        shot_index = next(d for d in schema.dimensions if d.name == "shot_index")
        assert shot_index.is_calculated is True
        assert shot_index.is_spatial is True

    def test_cdp_required_fields(self) -> None:
        """Required fields cover spatial dims and coordinates."""
        template = Seismic3DCdpGathersTemplate(data_domain="time", gather_domain="offset")
        schema = SchemaResolver().resolve(template)

        # Spatial dim keys + coordinate keys.
        required = schema.required_fields()
        assert {"inline", "crossline", "offset", "cdp_x", "cdp_y"}.issubset(required)
        assert "coordinate_scalar" not in required

    def test_template_crs_copied_onto_schema(self) -> None:
        """A configured template CRS is copied onto the resolved schema."""
        template = Seismic3DCdpGathersTemplate(data_domain="time", gather_domain="offset")
        template.crs = "EPSG:32610"
        schema = SchemaResolver().resolve(template)

        assert schema.crs == "EPSG:32610"


class TestSchemaResolverNonBinned:
    """NonBinned overrides collapse spatial dimensions into a single ``trace`` axis."""

    def test_collapses_named_dims_keeping_first_spatial_dim(self) -> None:
        """NonBinned collapses the named trailing dims into ``trace``, keeping the leading dim."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        # Streamer shot template default chunk shape is (8, 1, 128, 2048).
        overrides = GridOverrides(non_binned=True, chunksize=64, non_binned_dims=["cable", "channel"])
        schema = _resolve_with_overrides(template, overrides)

        names = [d.name for d in schema.dimensions]
        assert names == ["shot_point", "trace", "time"]
        # shot_point keeps its original chunk (8); trace gets the override (64); vertical (2048) preserved.
        assert schema.chunk_shape == (8, 64, 2048)

    def test_explicit_non_binned_dims(self) -> None:
        """Explicit ``non_binned_dims`` collapse only the named dimensions into ``trace``."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        overrides = GridOverrides(non_binned=True, chunksize=128, non_binned_dims=["channel"])
        schema = _resolve_with_overrides(template, overrides)

        names = [d.name for d in schema.dimensions]
        assert names == ["shot_point", "cable", "trace", "time"]
        # shot_point=8, cable=1 preserved; trace=128 (override); vertical=2048.
        assert schema.chunk_shape == (8, 1, 128, 2048)

    def test_coordinate_dimensions_collapsed_when_referenced(self) -> None:
        """Coordinates referencing collapsed dims are rewritten to depend on ``trace``."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        overrides = GridOverrides(non_binned=True, chunksize=64, non_binned_dims=["cable", "channel"])
        schema = _resolve_with_overrides(template, overrides)
        # group_coord_x originally depends on (shot_point, cable, channel). After NonBinned
        # collapses cable+channel, it should depend on (shot_point, trace).
        group_coord_x = next(c for c in schema.coordinates if c.name == "group_coord_x")
        assert group_coord_x.dimensions == ("shot_point", "trace")

    def test_grid_override_provenance_not_in_schema_metadata(self) -> None:
        """The resolver is mechanics-only: override provenance is attached at the dataset level."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        overrides = GridOverrides(non_binned=True, chunksize=64, non_binned_dims=["channel"])
        schema = _resolve_with_overrides(template, overrides)
        assert "gridOverrides" not in schema.metadata

    def test_crs_survives_schema_effect(self) -> None:
        """Layout reshape keeps the template CRS on the resolved schema."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        template.crs = "EPSG:32610"
        overrides = GridOverrides(non_binned=True, chunksize=64, non_binned_dims=["cable", "channel"])
        schema = _resolve_with_overrides(template, overrides)

        assert schema.crs == "EPSG:32610"


class TestSchemaResolverHasDuplicates:
    """HasDuplicates overrides insert a 1-wide ``trace`` dimension before the vertical axis."""

    def test_inserts_trace_dim_with_chunksize_one(self) -> None:
        """HasDuplicates inserts a ``trace`` dim with chunksize 1 before the vertical dim."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        schema = _resolve_with_overrides(template, GridOverrides(has_duplicates=True))

        names = [d.name for d in schema.dimensions]
        assert names == ["shot_point", "cable", "channel", "trace", "time"]
        # Streamer shot default chunks (8, 1, 128, 2048); trace dim is a 1-wide chunk inserted
        # before the vertical dim.
        assert schema.chunk_shape == (8, 1, 128, 1, 2048)

    def test_has_duplicates_provenance_not_in_schema_metadata(self) -> None:
        """The resolver does not record override provenance in schema metadata."""
        template = Seismic3DStreamerShotGathersTemplate(data_domain="time")
        schema = _resolve_with_overrides(template, GridOverrides(has_duplicates=True))
        assert "gridOverrides" not in schema.metadata


class TestMissingCalculatedDimensions:
    """Tests for ``ResolvedSchema.missing_calculated_dimensions``."""

    def _schema(self) -> ResolvedSchema:
        return ResolvedSchema(
            name="Calc",
            dimensions=[
                DimensionSpec(name="receiver", is_spatial=True),
                DimensionSpec(name="shot_index", is_spatial=True, is_calculated=True),
                DimensionSpec(name="time", is_spatial=False),
            ],
            coordinates=[],
            chunk_shape=(2, 2, 4),
        )

    def test_reports_missing_calculated_dim(self) -> None:
        """A calculated dim absent from produced names is reported."""
        schema = self._schema()
        assert schema.missing_calculated_dimensions(["receiver", "time"]) == ["shot_index"]

    def test_empty_when_calculated_dim_produced(self) -> None:
        """Nothing is missing once the calculated dim is produced."""
        schema = self._schema()
        assert schema.missing_calculated_dimensions(["receiver", "shot_index", "time"]) == []

    def test_non_calculated_dims_are_never_reported(self) -> None:
        """A missing non-calculated spatial dim is not flagged by this check."""
        schema = self._schema()
        # 'receiver' is read from headers, not calculated, so its absence is not reported here.
        assert schema.missing_calculated_dimensions(["time"]) == ["shot_index"]

    def test_rejects_invalid_chunk_and_shard_shapes(self) -> None:
        """``ResolvedSchema`` fails fast on invalid chunk rank, zero chunks, or bad shards."""
        dims = [DimensionSpec(name="inline", is_spatial=True), DimensionSpec(name="time", is_spatial=False)]
        with pytest.raises(ValueError, match="chunk_shape.*has 3 dimensions, expected 2"):
            ResolvedSchema(name="Bad", dimensions=dims, coordinates=[], chunk_shape=(4, 4, 4))
        with pytest.raises(ValueError, match="chunk_shape.*must contain positive integers or -1"):
            ResolvedSchema(name="Bad", dimensions=dims, coordinates=[], chunk_shape=(0, 4))
        with pytest.raises(ValueError, match="positive integer multiple"):
            ResolvedSchema(name="Bad", dimensions=dims, coordinates=[], chunk_shape=(4, 4), shard_shape=(6, 8))
        with pytest.raises(ValueError, match="cannot use concrete extent"):
            ResolvedSchema(name="Bad", dimensions=dims, coordinates=[], chunk_shape=(-1, 4), shard_shape=(8, 8))
