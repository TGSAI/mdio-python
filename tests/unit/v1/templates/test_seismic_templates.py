"""Unit tests for concrete seismic dataset template implementations."""

import pytest

from mdio.builder.schemas.chunk_grid import RegularChunkGrid
from mdio.builder.template_registry import TemplateRegistry
from mdio.builder.template_registry import get_template
from mdio.builder.templates.base import AbstractDatasetTemplate
from mdio.builder.templates.seismic_2d_poststack import Seismic2DPostStackTemplate


class TestSeismicTemplates:
    """Test cases for Seismic2DPostStackTemplate."""

    def test_chunk_shape_assignment(self) -> None:
        """Test that chunk shape is assigned correctly."""
        template = Seismic2DPostStackTemplate("time")
        template.build_dataset("test", (50, 50))
        template.full_chunk_shape = (32, 32)

        assert template._var_chunk_shape == (32, 32)

    def test_chunk_shape_assignment_exception(self) -> None:
        """Test that chunk shape assignment raises exception for invalid dimensions."""
        template = Seismic2DPostStackTemplate("time")
        template.build_dataset("test", (50, 50))

        with pytest.raises(ValueError, match="chunk_shape.*has.*dimensions, expected"):
            template.full_chunk_shape = (32, 32, 32)

    def test_chunk_shape_with_minus_one_before_build(self) -> None:
        """Test that chunk shape can be set with -1 before build_dataset."""
        template = Seismic2DPostStackTemplate("time")

        # Should be able to set chunk shape with -1 before build_dataset
        template.full_chunk_shape = (32, -1)

        # Before build_dataset, getter should return unexpanded values
        assert template.full_chunk_shape == (32, -1)
        assert template._var_chunk_shape == (32, -1)

    def test_chunk_shape_with_minus_one_after_build(self) -> None:
        """Test that -1 values are expanded after build_dataset."""
        template = Seismic2DPostStackTemplate("time")
        template.full_chunk_shape = (32, -1)

        # Build dataset with specific sizes
        template.build_dataset("test", (100, 200))

        # After build_dataset, getter should expand -1 to dimension size
        assert template.full_chunk_shape == (32, 200)
        assert template._var_chunk_shape == (32, -1)  # Internal storage unchanged

    def test_chunk_shape_validation_invalid_values(self) -> None:
        """Test that chunk shape setter rejects invalid values."""
        template = Seismic2DPostStackTemplate("time")
        template.build_dataset("test", (50, 50))

        # Test rejection of 0
        with pytest.raises(ValueError, match="chunk_shape.*must contain positive integers or -1"):
            template.full_chunk_shape = (32, 0)

        # Test rejection of negative values other than -1
        with pytest.raises(ValueError, match="chunk_shape.*must contain positive integers or -1"):
            template.full_chunk_shape = (32, -2)

        # Test that positive values and -1 are accepted
        template.full_chunk_shape = (32, -1)  # Should not raise
        template.full_chunk_shape = (32, 16)  # Should not raise

    def test_shard_shape_assignment(self) -> None:
        """Shard shapes preserve full-axis placeholders and can be disabled."""
        template = Seismic2DPostStackTemplate("time")
        assert template.full_shard_shape is None

        template.full_shard_shape = (64, -1)
        assert template.full_shard_shape == (64, -1)

        template.full_shard_shape = None
        assert template.full_shard_shape is None

    def test_shard_shape_validation(self) -> None:
        """Shard shape rank and values are validated before dataset construction."""
        template = Seismic2DPostStackTemplate("time")

        with pytest.raises(ValueError, match="shard_shape.*has.*dimensions, expected"):
            template.full_shard_shape = (64, 64, 64)
        with pytest.raises(ValueError, match="shard_shape.*must contain positive integers or -1"):
            template.full_shard_shape = (64, 0)
        with pytest.raises(ValueError, match="shard_shape.*must contain positive integers or -1"):
            template.full_shard_shape = (64, -2)

    def test_all_templates_inherit_from_abstract(self) -> None:
        """Test that all concrete templates inherit from AbstractDatasetTemplate."""
        registry = TemplateRegistry()
        template_names = registry.list_all_templates()

        for template_name in template_names:
            template = registry.get(template_name)
            assert isinstance(template, AbstractDatasetTemplate)
            # That each template has the required properties and methods
            assert hasattr(template, "name")
            assert hasattr(template, "default_variable_name")
            assert hasattr(template, "trace_domain")
            assert hasattr(template, "dimension_names")
            assert hasattr(template, "coordinate_names")
            assert hasattr(template, "build_dataset")

        assert len(template_names) == len(set(template_names)), f"Duplicate template names found: {template_names}"

    def test_crs_forwarded_by_build_dataset(self) -> None:
        """Test that a configured template CRS is stored on the built dataset."""
        template = Seismic2DPostStackTemplate("time")
        template.crs = "EPSG:32610"

        dataset = template.build_dataset("Line", sizes=(4, 8))

        assert dataset.metadata.crs == "EPSG:32610"

    def test_all_registered_templates_define_valid_sharded_defaults(self) -> None:
        """Every built-in template defaults to unsharded and offers a valid sharded layout."""
        registry = TemplateRegistry()

        for template_name in registry.list_all_templates():
            legacy = get_template(template_name)
            assert legacy.full_shard_shape is None

            sharded = get_template(template_name, sharded=True)
            assert sharded.full_shard_shape is not None
            assert len(sharded.configured_chunk_shape) == len(sharded.dimension_names)
            assert len(sharded.full_shard_shape) == len(sharded.dimension_names)

            grid = RegularChunkGrid.resolved(
                sharded.configured_chunk_shape,
                sharded.full_shard_shape,
                sharded.full_shard_shape,
            )
            assert grid.configuration.shard_shape == sharded.full_shard_shape

    def test_use_sharded_layout_returns_self_and_errors_when_undefined_or_invalid(self) -> None:
        """``use_sharded_layout`` updates shapes atomically and rejects missing or misaligned defaults."""
        template = Seismic2DPostStackTemplate("time")
        assert template.use_sharded_layout() is template
        assert template.full_chunk_shape == (512, 256)
        assert template.full_shard_shape == (4096, 1024)

        class _NoDefaultShardingTemplate(Seismic2DPostStackTemplate):
            def __init__(self) -> None:
                super().__init__("time")
                self._default_sharded_chunk_shape = None
                self._default_sharded_shard_shape = None

        no_default = _NoDefaultShardingTemplate()
        with pytest.raises(ValueError, match="does not define a default sharded layout"):
            no_default.use_sharded_layout()
        assert no_default.full_shard_shape is None

        misaligned = Seismic2DPostStackTemplate("time")
        misaligned._default_sharded_chunk_shape = (64, 64)
        misaligned._default_sharded_shard_shape = (100, 128)
        with pytest.raises(ValueError, match="positive integer multiple"):
            misaligned.use_sharded_layout()
        assert misaligned.full_chunk_shape == (1024, 1024)
        assert misaligned.full_shard_shape is None
