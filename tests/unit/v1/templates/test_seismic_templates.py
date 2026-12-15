"""Unit tests for concrete seismic dataset template implementations."""

import pytest

from mdio.builder.template_registry import TemplateRegistry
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

    def test_shard_shape_assignment_and_resolution(self) -> None:
        """Shard shape stays configuration-only and resolves ``-1`` against each build's sizes."""
        template = Seismic2DPostStackTemplate("time")
        assert template.full_shard_shape is None

        template.full_chunk_shape = (32, 128)
        template.full_shard_shape = (64, -1)
        assert template.full_shard_shape == (64, -1)

        # 2001 is not a multiple of 128; -1 must round up to 2048 (16 * 128).
        ds_large = template.build_dataset("test_large", (100, 2001))
        amp_large = next(v for v in ds_large.variables if v.name == "amplitude")
        assert amp_large.metadata is not None
        assert amp_large.metadata.chunk_grid is not None
        assert amp_large.metadata.chunk_grid.configuration.shard_shape == (64, 2048)
        assert template.full_shard_shape == (64, -1)

        # Reusing the same template with new dimensions must resolve against the new sizes.
        ds_small = template.build_dataset("test_small", (100, 300))
        amp_small = next(v for v in ds_small.variables if v.name == "amplitude")
        assert amp_small.metadata is not None
        assert amp_small.metadata.chunk_grid is not None
        assert amp_small.metadata.chunk_grid.configuration.shard_shape == (64, 384)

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

    def test_invalid_sharding_does_not_resolve_template_chunks(self) -> None:
        """Reject concrete shards on full-axis chunks before recording build sizes."""
        template = Seismic2DPostStackTemplate("time")
        template.full_chunk_shape = (4, -1)
        template.full_shard_shape = (8, 16)

        with pytest.raises(ValueError, match="cannot use concrete extent"):
            template.build_dataset("invalid", sizes=(8, 8))

        assert template.full_chunk_shape == (4, -1)

    def test_failed_build_retains_previous_chunk_shape(self) -> None:
        """A failure after resolving chunks must not replace the last successful sizes."""
        template = Seismic2DPostStackTemplate("time")
        template.full_chunk_shape = (4, -1)
        template.build_dataset("valid", sizes=(8, 16))

        with pytest.raises(ValueError, match="greater than 0"):
            template.build_dataset("invalid", sizes=(0, 32))

        assert template.full_chunk_shape == (4, 16)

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

    def test_build_dataset_respects_overridden_full_chunk_shape(self) -> None:
        """Subclasses overriding ``full_chunk_shape`` have that shape applied to the data variable."""

        class _CustomChunkTemplate(Seismic2DPostStackTemplate):
            @property
            def full_chunk_shape(self) -> tuple[int, ...]:
                return (16, 32)

            @full_chunk_shape.setter
            def full_chunk_shape(self, shape: tuple[int, ...]) -> None:
                self._var_chunk_shape = shape

        template = _CustomChunkTemplate("time")
        template.full_shard_shape = (32, 64)
        dataset = template.build_dataset("Custom", sizes=(50, 64))
        amp = next(v for v in dataset.variables if v.name == "amplitude")
        assert amp.metadata is not None
        assert amp.metadata.chunk_grid is not None
        assert amp.metadata.chunk_grid.configuration.chunk_shape == (16, 32)
        assert amp.metadata.chunk_grid.configuration.shard_shape == (32, 64)

    def test_build_dataset_passes_current_sizes_to_legacy_getter(self) -> None:
        """Size-dependent chunk getters see each build's sizes, including on reuse."""

        class _SizedChunkTemplate(Seismic2DPostStackTemplate):
            @property
            def full_chunk_shape(self) -> tuple[int, ...]:
                return (4, self._dim_sizes[1] // 2)

            @full_chunk_shape.setter
            def full_chunk_shape(self, shape: tuple[int, ...]) -> None:
                self._var_chunk_shape = shape

        template = _SizedChunkTemplate("time")
        template.full_chunk_shape = (4, -1)
        for size in (16, 32):
            dataset = template.build_dataset("Custom", sizes=(8, size))
            amp = next(v for v in dataset.variables if v.name == "amplitude")
            assert amp.metadata is not None
            assert amp.metadata.chunk_grid is not None
            assert amp.metadata.chunk_grid.configuration.chunk_shape == (4, size // 2)
            assert template.configured_chunk_shape == (4, -1)

    def test_build_dataset_setter_only_override_still_validates_placeholders(self) -> None:
        """Overriding only the setter creates a new property descriptor with the default getter."""

        class _CustomSetterTemplate(Seismic2DPostStackTemplate):
            @AbstractDatasetTemplate.full_chunk_shape.setter
            def full_chunk_shape(self, shape: tuple[int, ...]) -> None:
                self._var_chunk_shape = shape

        template = _CustomSetterTemplate("time")
        template.full_chunk_shape = (4, -1)
        template.full_shard_shape = (8, 16)

        with pytest.raises(ValueError, match="cannot use concrete extent"):
            template.build_dataset("Custom", sizes=(8, 8))
