"""Tests the schema v1 root ``dimensions`` catalog (NamedDimension at dataset level).

Covers the root field acceptance/omission contract, builder registry wiring,
duplicate merge/conflict rules, xarray placeholder resolution from the merged
catalog, and real-store round trips for header-only datasets.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from pydantic import ValidationError

from mdio import to_mdio
from mdio.api.io import open_mdio
from mdio.builder.dataset_builder import MDIODatasetBuilder
from mdio.builder.schemas.dimension import NamedDimension
from mdio.builder.schemas.dtype import ScalarType
from mdio.builder.schemas.v1.dataset import Dataset
from mdio.builder.schemas.v1.dataset import DatasetMetadata
from mdio.builder.schemas.v1.variable import HeaderVariable
from mdio.builder.schemas.v1.variable import Variable
from mdio.builder.xarray_builder import _get_all_named_dimensions
from mdio.builder.xarray_builder import to_xarray_dataset

if TYPE_CHECKING:
    from pathlib import Path

METADATA = {"name": "campos_3d", "apiVersion": "1.0.0", "createdOn": "2024-01-01T00:00:00+00:00"}

ROOT_DIMS_CREATION_JSON = {
    "metadata": METADATA,
    "variables": [],
    "headerVariables": [
        {"name": "trace_header", "dataType": "U16", "dimensions": ["inline"]},
    ],
    "dimensions": [{"name": "inline", "size": 4}],
}


def make_metadata() -> DatasetMetadata:
    """Return a minimal valid DatasetMetadata for direct construction."""
    return DatasetMetadata(name="test_dataset", api_version="1.0.0", created_on="2024-01-01T00:00:00Z")


# --- Model: root field acceptance and omission ---


def test_model_validate_accepts_root_dimensions_catalog() -> None:
    """A creation JSON with a root dimensions catalog validates into NamedDimension models."""
    dataset = Dataset.model_validate(ROOT_DIMS_CREATION_JSON)

    assert dataset.dimensions == [NamedDimension(name="inline", size=4)]
    assert dataset.header_variables is not None
    assert dataset.header_variables[0].dimensions == ["inline"]


def test_root_dimensions_serialize_by_alias_and_omit_when_none() -> None:
    """Root dims serialize under 'dimensions'; None omits the key, never null."""
    with_dims = Dataset.model_validate(ROOT_DIMS_CREATION_JSON)
    without_dims = Dataset.model_validate({"metadata": METADATA, "variables": []})

    dumped_with = with_dims.model_dump(by_alias=True)
    dumped_without = without_dims.model_dump(by_alias=True)
    json_without = json.loads(without_dims.model_dump_json(by_alias=True))

    assert dumped_with["dimensions"] == [{"name": "inline", "size": 4}]
    assert "dimensions" not in dumped_without
    assert "dimensions" not in json_without


def test_dataset_without_headers_or_dims_keeps_serialization_shape() -> None:
    """A header-free dataset serializes without either optional root key."""
    dataset = Dataset.model_validate(
        {
            "metadata": METADATA,
            "variables": [
                {"name": "seismic", "dataType": "float32", "dimensions": [{"name": "inline", "size": 4}]},
            ],
        }
    )

    dumped = dataset.model_dump(by_alias=True)

    assert set(dumped) == {"metadata", "variables"}


def test_scalar_header_only_creation_json_has_no_root_dimensions() -> None:
    """A scalar header-only dataset validates and serializes without a useless root field."""
    creation_json = {
        "metadata": METADATA,
        "variables": [],
        "headerVariables": [{"name": "segy_file_header", "dataType": "U1", "dimensions": []}],
    }
    dataset = Dataset.model_validate(creation_json)

    assert dataset.dimensions is None
    dumped = dataset.model_dump(by_alias=True)
    assert "headerVariables" in dumped
    assert "dimensions" not in dumped


def test_direct_construction_with_root_dims_round_trips() -> None:
    """Direct Dataset construction with standalone dims is a supported route."""
    dataset = Dataset(
        variables=[],
        metadata=make_metadata(),
        header_variables=[HeaderVariable(name="trace_header", data_type="U16", dimensions=["inline"])],
        dimensions=[NamedDimension(name="inline", size=4)],
    )

    dumped = dataset.model_dump(by_alias=True)
    reloaded = Dataset.model_validate(dumped)

    assert reloaded.dimensions == [NamedDimension(name="inline", size=4)]
    assert reloaded == dataset


# --- extra="forbid" regressions ---


def test_unknown_root_key_still_rejected_when_dimensions_present() -> None:
    """extra='forbid' keeps rejecting unknown root keys alongside the new field."""
    creation_json = {**ROOT_DIMS_CREATION_JSON, "bogusRootKey": []}

    with pytest.raises(ValidationError, match="bogusRootKey"):
        Dataset.model_validate(creation_json)


def test_unknown_key_inside_root_dimension_rejected() -> None:
    """Unknown keys inside a root dimension entry are rejected, not ignored."""
    creation_json = {
        **ROOT_DIMS_CREATION_JSON,
        "dimensions": [{"name": "inline", "size": 4, "units": "m"}],
    }

    with pytest.raises(ValidationError) as exc_info:
        Dataset.model_validate(creation_json)

    errors = exc_info.value.errors()
    assert any(error["type"] == "extra_forbidden" and error["loc"][-1] == "units" for error in errors), (
        f"expected extra_forbidden at 'units', got: {errors}"
    )


# --- NamedDimension model contract ---


@pytest.mark.parametrize("size", [-4, 0])
def test_named_dimension_rejects_nonpositive_size(size: int) -> None:
    """Negative and zero sizes are rejected by the model (exclusiveMinimum 0)."""
    with pytest.raises(ValidationError):
        NamedDimension(name="inline", size=size)


def test_named_dimension_json_schema_matches_cpp_defs_contract() -> None:
    """Generated schema: name+size only, additionalProperties false, size exclusiveMinimum 0."""
    schema = NamedDimension.model_json_schema()

    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"name", "size"}
    assert schema["properties"]["size"]["exclusiveMinimum"] == 0
    assert schema["properties"]["size"]["type"] == "integer"


def test_dataset_json_schema_declares_root_dimensions_property() -> None:
    """The Dataset JSON schema carries the root property and the NamedDimension defs."""
    schema = Dataset.model_json_schema()

    assert "dimensions" in schema["properties"]
    assert "NamedDimension" in schema["$defs"]


# --- Builder add_dimension: integer/positive guards, idempotence, conflict ---


@pytest.mark.parametrize("size", [True, False, 4.0, 4.5, "4", None, 0, -4])
def test_add_dimension_rejects_non_integer_and_nonpositive_sizes(size: object) -> None:
    """The builder rejects bool/float/str/nonpositive sizes before any write.

    bool is an int subclass in Python (``isinstance(True, int)`` is True) but is
    not a valid dimension size, so the guard must reject it explicitly.
    """
    with pytest.raises(ValueError, match="'size' must be a positive integer"):
        MDIODatasetBuilder("test_dataset").add_dimension("inline", size)  # type: ignore[arg-type]


def test_add_dimension_same_name_and_size_is_idempotent() -> None:
    """Re-adding a dimension with the same name AND size is a no-op merge."""
    builder = MDIODatasetBuilder("test_dataset").add_dimension("inline", 4).add_dimension("inline", 4)

    assert len(builder._dimensions) == 1
    dataset = builder.build()
    assert dataset.dimensions is None  # no headers -> no root catalog


def test_add_dimension_conflicting_size_raises() -> None:
    """Re-adding a dimension with a different size is a conflicting declaration."""
    builder = MDIODatasetBuilder("test_dataset").add_dimension("inline", 100)

    with pytest.raises(ValueError, match="conflicting size"):
        builder.add_dimension("inline", 200)


# --- Builder build(): root catalog wiring ---


def test_build_header_only_with_registry_dims_emits_root_catalog() -> None:
    """A header-only dataset with registered dims carries the root catalog."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_dimension("crossline", 5)
        .add_header_variable("trace_header", dimensions=("inline", "crossline"), data_type="U16")
        .build()
    )

    assert dataset.dimensions == [NamedDimension(name="inline", size=4), NamedDimension(name="crossline", size=5)]
    assert dataset.header_variables is not None
    assert dataset.header_variables[0].dimensions == ["inline", "crossline"]


def test_build_scalar_header_only_keeps_root_dimensions_none() -> None:
    """A scalar header needs no declarations: registry dims alone create no catalog."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_header_variable("segy_file_header", data_type="U1")
        .build()
    )

    assert dataset.dimensions is None
    dumped = dataset.model_dump(by_alias=True)
    assert "headerVariables" in dumped
    assert "dimensions" not in dumped


def test_build_variable_anchored_dims_not_duplicated_into_root() -> None:
    """Dims a variable embeds are not duplicated into the root catalog."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("trace_header", dimensions=("inline",), data_type="U16")
        .build()
    )

    assert dataset.dimensions is None
    dumped = dataset.model_dump(by_alias=True)
    assert "dimensions" not in dumped
    assert "headerVariables" in dumped


def test_build_root_catalog_lists_only_header_needed_standalone_dims() -> None:
    """Only standalone dims needed by headers enter the root catalog."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_dimension("crossline", 5)
        .add_dimension("unused", 7)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("trace_header", dimensions=("inline", "crossline"), data_type="U16")
        .build()
    )

    # inline: anchored by the variable -> not standalone; crossline: standalone
    # and header-needed; unused: registered but needed by no header.
    assert dataset.dimensions == [NamedDimension(name="crossline", size=5)]


def test_add_header_variable_shaped_with_registry_only_dims_accepted() -> None:
    """A shaped header whose labels are registered is accepted without any variable.

    The root dimensions catalog is fed by add_dimension: labels resolve through
    the registry, not only through variable-embedded NamedDimensions.
    """
    builder = MDIODatasetBuilder("test_dataset").add_dimension("inline", 4)
    builder.add_header_variable("trace_header", dimensions=("inline",), data_type="U16")
    dataset = builder.build()

    assert dataset.header_variables is not None
    assert dataset.header_variables[0].dimensions == ["inline"]
    assert dataset.dimensions == [NamedDimension(name="inline", size=4)]


# --- xarray conversion: merged registry ---


def test_to_xarray_dataset_header_only_resolves_shape_from_root_dimensions() -> None:
    """A shaped header-only dataset materializes the full shape from the root catalog."""
    dataset = Dataset(
        variables=[],
        metadata=make_metadata(),
        header_variables=[HeaderVariable(name="trace_header", data_type="U16", dimensions=["inline"])],
        dimensions=[NamedDimension(name="inline", size=4)],
    )

    xr_ds = to_xarray_dataset(dataset)
    header = xr_ds["trace_header"]

    assert header.dims == ("inline",)
    assert header.shape == (4,)
    assert header.dtype == np.dtype("<U16")


def test_get_all_named_dimensions_merges_root_and_embedded() -> None:
    """The conversion registry merges root declarations with variable-embedded dims."""
    dataset = Dataset(
        variables=[
            Variable(
                name="data",
                data_type=ScalarType.FLOAT32,
                dimensions=[NamedDimension(name="crossline", size=5)],
            ),
        ],
        metadata=make_metadata(),
        dimensions=[NamedDimension(name="inline", size=4)],
    )

    all_dims = _get_all_named_dimensions(dataset)

    assert set(all_dims) == {"inline", "crossline"}


def test_get_all_named_dimensions_conflicting_sizes_raise() -> None:
    """Root and variable-embedded declarations of one name with different sizes conflict."""
    dataset = Dataset(
        variables=[
            Variable(
                name="data",
                data_type=ScalarType.FLOAT32,
                dimensions=[NamedDimension(name="inline", size=8)],
            ),
        ],
        metadata=make_metadata(),
        dimensions=[NamedDimension(name="inline", size=4)],
    )

    with pytest.raises(ValueError, match="conflicting sizes"):
        _get_all_named_dimensions(dataset)


def test_to_xarray_dataset_unresolvable_label_with_root_catalog_still_raises() -> None:
    """A header label absent from both root catalog and variables fails loudly."""
    dataset = Dataset(
        variables=[],
        metadata=make_metadata(),
        header_variables=[HeaderVariable(name="hdr", data_type="U16", dimensions=["ghost"])],
        dimensions=[NamedDimension(name="inline", size=4)],
    )

    with pytest.raises(ValueError, match="'ghost' can't be resolved"):
        to_xarray_dataset(dataset)


def test_to_xarray_dataset_duplicate_root_dimension_conflict_raises() -> None:
    """Two root declarations of one name with different sizes conflict on conversion.

    Direct Dataset construction allows duplicate entries in the root catalog;
    the conversion must fail first instead of silently keeping the last one.
    No store is opened (supported conversion before write).
    """
    dataset = Dataset(
        variables=[],
        metadata=make_metadata(),
        header_variables=[HeaderVariable(name="trace_header", data_type="U16", dimensions=["inline"])],
        dimensions=[NamedDimension(name="inline", size=4), NamedDimension(name="inline", size=8)],
    )

    with pytest.raises(ValueError, match="conflicting sizes"):
        to_xarray_dataset(dataset)


# --- Real-store round trips ---


def test_root_dimensions_v240_header_only_real_store_round_trip(tmp_path: Path) -> None:
    """V240 header-only + root dims: real to_mdio/open_mdio round trip.

    Direct Dataset construction with variables=[], a shaped V240 header and a
    root dimensions catalog must write a real store whose reopened header has
    the void dtype, zero-filled 240-byte payloads and preserved metadata.
    """
    dataset = Dataset(
        variables=[],
        metadata=make_metadata(),
        header_variables=[
            HeaderVariable(
                name="raw_trace_header",
                long_name="Raw SEG-Y trace header",
                data_type=ScalarType.BYTES240,
                dimensions=["inline"],
            ),
        ],
        dimensions=[NamedDimension(name="inline", size=4)],
    )

    xr_ds = to_xarray_dataset(dataset)
    assert xr_ds["raw_trace_header"].shape == (4,)
    assert xr_ds["raw_trace_header"].dtype == np.dtype("V240")
    assert xr_ds["raw_trace_header"].attrs["long_name"] == "Raw SEG-Y trace header"

    output_path = f"{tmp_path}/root_dims_v240.zarr"
    to_mdio(xr_ds, output_path=output_path, mode="w-", compute=True)

    reopened = open_mdio(output_path)

    assert reopened["raw_trace_header"].dtype == np.dtype("V240")
    assert reopened["raw_trace_header"].dims == ("inline",)
    assert reopened["raw_trace_header"].values.tobytes() == b"\x00" * (4 * 240)
    assert reopened["raw_trace_header"].attrs["long_name"] == "Raw SEG-Y trace header"


def test_root_dimensions_builder_header_only_store_round_trip(tmp_path: Path) -> None:
    """Builder header-only dataset (registry dims) writes and reopens typed fills."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_header_variable(
            "u_header",
            dimensions=("inline",),
            long_name="Textual header",
            data_type="U1",
            attributes={"encoding": "ascii"},
        )
        .add_header_variable("s_header", dimensions=("inline",), data_type="S8")
        .build()
    )

    assert dataset.dimensions == [NamedDimension(name="inline", size=4)]

    xr_ds = to_xarray_dataset(dataset)
    output_path = f"{tmp_path}/root_dims_us.zarr"
    to_mdio(xr_ds, output_path=output_path, mode="w-", compute=True)

    reopened = open_mdio(output_path)

    assert reopened["u_header"].dtype == np.dtype("<U1")
    assert reopened["s_header"].dtype == np.dtype("S8")
    np.testing.assert_array_equal(reopened["u_header"].values, np.array([""] * 4, dtype="<U1"))
    np.testing.assert_array_equal(reopened["s_header"].values, np.array([b""] * 4, dtype="S8"))
    assert reopened["u_header"].attrs["encoding"] == "ascii"
    assert reopened["u_header"].attrs["long_name"] == "Textual header"
