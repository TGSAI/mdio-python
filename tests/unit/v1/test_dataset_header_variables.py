"""Tests the schema v1 headerVariables extension (Dataset/HeaderVariable public API)."""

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
from mdio.builder.xarray_builder import to_xarray_dataset

if TYPE_CHECKING:
    from pathlib import Path

METADATA = {"name": "campos_3d", "apiVersion": "1.0.0", "createdOn": "2024-01-01T00:00:00+00:00"}

HEADER_ENTRY = {
    "name": "segy_file_header",
    "longName": "SEG-Y file header",
    "dataType": "U32",
    "dimensions": [],
    "metadata": {"attributes": {"textHeader": "C01 EXAMPLE", "binaryHeader": {"job_id": 1}}},
}

HEADER_ONLY_CREATION_JSON = {
    "metadata": METADATA,
    "variables": [],
    "headerVariables": [HEADER_ENTRY],
}

NORMAL_CREATION_JSON = {
    "metadata": METADATA,
    "variables": [{"name": "seismic", "dataType": "float32", "dimensions": ["inline"]}],
    "headerVariables": [HEADER_ENTRY],
}


def make_dataset_with_headers() -> Dataset:
    """Build a dataset with one scalar and one shaped header variable."""
    builder = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_dimension("crossline", 5)
        .add_variable("data", dimensions=("inline", "crossline"), data_type=ScalarType.FLOAT32)
        .add_header_variable(
            "segy_file_header",
            long_name="SEG-Y file header",
            data_type="U1",
            attributes={"textHeader": "C01 EXAMPLE"},
        )
        .add_header_variable(
            "trace_header",
            dimensions=("inline", "crossline"),
            data_type="U16",
            attributes={"trace_count": 2},
        )
    )
    return builder.build()


# --- Schema acceptance and serialization ---


def test_model_validate_accepts_cpp_creation_json_with_header_variables() -> None:
    """A C++-shaped creation JSON with variables and headerVariables validates."""
    dataset = Dataset.model_validate(NORMAL_CREATION_JSON)

    assert dataset.header_variables is not None
    assert [header.name for header in dataset.header_variables] == ["segy_file_header"]
    assert [variable.name for variable in dataset.variables] == ["seismic"]


def test_model_validate_accepts_header_only_creation_json() -> None:
    """A header-only creation JSON (empty variables) validates."""
    dataset = Dataset.model_validate(HEADER_ONLY_CREATION_JSON)

    assert dataset.variables == []
    assert dataset.header_variables is not None
    assert dataset.header_variables[0].name == "segy_file_header"


def test_model_dump_emits_header_variables_camel_case() -> None:
    """model_dump emits the root key and camelCase entry keys, matching the C++ form."""
    dumped = Dataset.model_validate(HEADER_ONLY_CREATION_JSON).model_dump(by_alias=True, exclude_none=True)

    assert "headerVariables" in dumped
    entry = dumped["headerVariables"][0]
    assert entry["name"] == "segy_file_header"
    assert entry["longName"] == "SEG-Y file header"
    assert entry["dataType"] == "U32"
    assert entry["dimensions"] == []
    assert entry["metadata"]["attributes"] == {"textHeader": "C01 EXAMPLE", "binaryHeader": {"job_id": 1}}


def test_model_dump_omits_header_variables_when_unset() -> None:
    """Old creation JSONs without the key validate and re-serialize without it."""
    old_creation_json = {"metadata": METADATA, "variables": []}

    dataset = Dataset.model_validate(old_creation_json)
    assert dataset.header_variables is None

    dumped = dataset.model_dump(by_alias=True, exclude_none=True)
    assert "headerVariables" not in dumped


def test_creation_json_round_trip_preserves_all_header_fields() -> None:
    """Name, longName, dataType, dimensions and nested attributes survive a full round trip."""
    full_entry = {
        "name": "trace_header",
        "longName": "Trace header words",
        "dataType": "U16",
        "dimensions": ["inline", "crossline"],
        "metadata": {
            "attributes": {
                "textHeader": "C01 EXAMPLE",
                "binaryHeader": {"job_id": 1, "sample_rate": [2, 4]},
                "flag": True,
            }
        },
    }
    creation_json = {"metadata": METADATA, "variables": [], "headerVariables": [full_entry]}

    first_dump = Dataset.model_validate(creation_json).model_dump(by_alias=True, exclude_none=True)
    second_dump = Dataset.model_validate(first_dump).model_dump(by_alias=True, exclude_none=True)

    assert first_dump == second_dump
    assert second_dump["headerVariables"][0] == full_entry


def test_scalar_header_dimensions_empty_list_round_trips() -> None:
    """A scalar header keeps its empty dimensions list through a round trip."""
    dumped = Dataset.model_validate(HEADER_ONLY_CREATION_JSON).model_dump(by_alias=True, exclude_none=True)

    assert dumped["headerVariables"][0]["dimensions"] == []


def test_empty_header_variables_list_is_accepted() -> None:
    """An explicit empty headerVariables array validates and serializes as an empty list."""
    creation_json = {**{k: v for k, v in HEADER_ONLY_CREATION_JSON.items() if k != "headerVariables"}}
    creation_json["headerVariables"] = []

    dataset = Dataset.model_validate(creation_json)

    assert dataset.header_variables == []
    dumped = dataset.model_dump(by_alias=True, exclude_none=True)
    assert dumped["headerVariables"] == []


def test_model_dump_by_alias_has_no_null_sentinels_for_header_fields() -> None:
    """Unset optional header fields serialize as absent keys, never null.

    The strict C++ creation-JSON schema has no null branches for the root
    ``headerVariables`` property or for the entries' ``longName``/``metadata``
    properties, so a default ``model_dump(by_alias=True)`` must be directly
    consumable by it.
    """
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("rich", data_type="U16", long_name="Rich header", attributes={})
        .add_header_variable("bare", data_type="U8")
        .build()
    )

    dumped = dataset.model_dump(by_alias=True)

    assert "headerVariables" in dumped
    rich, bare = dumped["headerVariables"]
    assert rich["longName"] == "Rich header"
    # Empty attributes are a valid metadata object, not a null sentinel
    assert rich["metadata"] == {"attributes": {}}
    assert "longName" not in bare
    assert "metadata" not in bare


def test_model_dump_omits_root_header_variables_key_by_default() -> None:
    """A dataset without headers omits the root key by default, without exclude_none."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .build()
    )

    assert "headerVariables" not in dataset.model_dump(by_alias=True)
    assert "headerVariables" not in json.loads(dataset.model_dump_json(by_alias=True))


def test_model_dump_json_has_no_null_sentinels_for_header_fields() -> None:
    """The JSON string dump agrees with the dict dump on absent-never-null."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("bare", data_type="U8")
        .build()
    )

    entry = json.loads(dataset.model_dump_json(by_alias=True))["headerVariables"][0]

    assert "longName" not in entry
    assert "metadata" not in entry


def test_model_dump_null_sentinel_removal_spares_pre_existing_variable_fields() -> None:
    """Only the newly introduced fields change; Variable serialization is untouched."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("bare", data_type="U8")
        .build()
    )

    variable_entry = dataset.model_dump(by_alias=True)["variables"][0]

    # Pre-existing Variable fields keep emitting their historical nulls
    assert variable_entry["compressor"] is None
    assert variable_entry["longName"] is None
    assert variable_entry["coordinates"] is None
    assert variable_entry["metadata"] is None


def test_model_dump_round_trips_without_null_sentinels() -> None:
    """The default by_alias dump validates back into an identical Dataset."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("rich", data_type="U16", long_name="Rich header", attributes={"k": "v"})
        .add_header_variable("bare", data_type="U8")
        .build()
    )

    reloaded = Dataset.model_validate(dataset.model_dump(by_alias=True))

    assert reloaded.header_variables is not None
    assert [h.name for h in reloaded.header_variables] == ["rich", "bare"]
    assert reloaded.header_variables[0].long_name == "Rich header"
    assert reloaded.header_variables[0].metadata is not None
    assert reloaded.header_variables[0].metadata.attributes == {"k": "v"}
    assert reloaded.header_variables[1].long_name is None
    assert reloaded.header_variables[1].metadata is None


# --- extra="forbid" regressions ---


def test_unknown_root_key_still_rejected() -> None:
    """extra='forbid' keeps rejecting unknown root keys after the extension."""
    creation_json = {**HEADER_ONLY_CREATION_JSON, "bogusRootKey": []}

    with pytest.raises(ValidationError, match="bogusRootKey"):
        Dataset.model_validate(creation_json)


def test_unknown_key_inside_header_variable_rejected() -> None:
    """Unknown keys inside a header variable entry are rejected, not ignored."""
    entry = {**HEADER_ENTRY, "compressor": None}
    creation_json = {"metadata": METADATA, "variables": [], "headerVariables": [entry]}

    with pytest.raises(ValidationError, match="compressor"):
        Dataset.model_validate(creation_json)


def test_unknown_key_inside_header_variable_metadata_rejected() -> None:
    """Unknown keys inside header variable metadata are rejected, not ignored."""
    entry = {**HEADER_ENTRY, "metadata": {"attributes": {}, "chunkGrid": {"name": "regular"}}}
    creation_json = {"metadata": METADATA, "variables": [], "headerVariables": [entry]}

    with pytest.raises(ValidationError, match="chunkGrid"):
        Dataset.model_validate(creation_json)


# --- data_type vocabulary ---


@pytest.mark.parametrize(("data_type", "expected"), [("U32", "U32"), ("S8", "S8"), ("V240", "V240")])
def test_header_variable_accepts_supported_dtypes(data_type: str, expected: str) -> None:
    """U<n>, S<n> and the raw V240 header type are accepted and serialize verbatim."""
    header = HeaderVariable(name="hdr", data_type=data_type, dimensions=[])

    assert header.data_type == expected
    assert header.model_dump(mode="json", by_alias=True)["dataType"] == expected


def test_header_variable_accepts_bytes240_enum_member() -> None:
    """ScalarType.BYTES240 is accepted and serializes as the 'V240' string."""
    header = HeaderVariable(name="hdr", data_type=ScalarType.BYTES240, dimensions=[])

    assert header.model_dump(mode="json", by_alias=True)["dataType"] == "V240"


@pytest.mark.parametrize("data_type", ["float32", "U0", "U01", "<U32", {"fields": [{"name": "a", "format": "int32"}]}])
def test_header_variable_rejects_unsupported_dtypes(data_type: object) -> None:
    """Numeric, malformed and structured types are rejected with a schema message."""
    with pytest.raises(ValidationError):
        HeaderVariable(name="hdr", data_type=data_type, dimensions=[])  # type: ignore[arg-type]


def test_header_variable_rejection_message_is_meaningful() -> None:
    """The dtype rejection names the accepted vocabulary instead of failing silently."""
    with pytest.raises(ValidationError, match="V240") as exc_info:
        HeaderVariable(name="hdr", data_type="float32", dimensions=[])

    assert "pattern" in str(exc_info.value)


@pytest.mark.parametrize("missing", ["name", "dataType", "dimensions"])
def test_header_variable_rejects_missing_required_fields(missing: str) -> None:
    """Missing required entry fields are rejected by the schema."""
    entry = {key: value for key, value in HEADER_ENTRY.items() if key != missing}

    with pytest.raises(ValidationError, match=missing):
        HeaderVariable.model_validate(entry)


# --- Builder ---


def test_add_header_variable_scalar_without_prior_dimension() -> None:
    """A scalar header needs neither dimensions nor a prior add_dimension call."""
    builder = MDIODatasetBuilder("test_dataset")
    builder.add_header_variable("segy_file_header", data_type="U1", attributes={"textHeader": "C01"})
    dataset = builder.build()

    assert dataset.header_variables is not None
    header = dataset.header_variables[0]
    assert header.name == "segy_file_header"
    assert header.data_type == "U1"
    assert header.dimensions == []
    assert header.metadata is not None
    assert header.metadata.attributes == {"textHeader": "C01"}


def test_add_header_variable_shaped_uses_registered_dimensions() -> None:
    """A shaped header carries the registered dimension labels it references."""
    builder = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("trace_header", dimensions=("inline",), data_type="U16")
    )
    dataset = builder.build()

    assert dataset.header_variables is not None
    assert dataset.header_variables[0].dimensions == ["inline"]


def test_add_header_variable_shaped_without_embedded_variable_accepted() -> None:
    """A shaped header whose dimensions are registered is accepted without variables.

    Previously labels only resolved through variable-embedded dimensions and
    this shape was rejected; the root dimensions catalog (fed by
    add_dimension) now carries standalone declarations, so the builder
    accepts it and build() emits the root catalog.
    """
    builder = MDIODatasetBuilder("test_dataset").add_dimension("inline", 4)
    builder.add_header_variable("trace_header", dimensions=("inline",), data_type="U16")

    dataset = builder.build()

    assert dataset.header_variables is not None
    assert dataset.header_variables[0].dimensions == ["inline"]
    assert dataset.dimensions == [NamedDimension(name="inline", size=4)]


def test_add_variable_name_collision_with_header_raises() -> None:
    """A variable name colliding with an existing header variable is rejected.

    This is the symmetric half of the guard in add_header_variable: without
    it, header-then-variable collisions slip through the builder and only
    fail late in to_xarray_dataset.
    """
    builder = MDIODatasetBuilder("test_dataset").add_header_variable("data", data_type="U1")
    builder = builder.add_dimension("inline", 4)

    with pytest.raises(ValueError, match="collides with an existing header variable"):
        builder.add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)


def test_add_header_variable_unregistered_dimension_label_raises() -> None:
    """An unregistered dimension label raises with the label named."""
    builder = MDIODatasetBuilder("test_dataset").add_dimension("inline", 4)

    with pytest.raises(ValueError, match="'crossline' is not found"):
        builder.add_header_variable("trace_header", dimensions=("crossline",), data_type="U16")


def test_add_header_variable_empty_name_raises() -> None:
    """An empty name is rejected like add_variable rejects it."""
    with pytest.raises(ValueError, match="'name' must be a non-empty string"):
        MDIODatasetBuilder("test_dataset").add_header_variable("", data_type="U1")


def test_add_header_variable_name_collision_with_variable_raises() -> None:
    """A header name colliding with an existing variable is rejected."""
    builder = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
    )

    with pytest.raises(ValueError, match="collides with an existing variable"):
        builder.add_header_variable("data", data_type="U1")


def test_add_header_variable_name_collision_with_header_raises() -> None:
    """A header name colliding with another header variable is rejected."""
    builder = MDIODatasetBuilder("test_dataset").add_header_variable("segy_file_header", data_type="U1")

    with pytest.raises(ValueError, match="twice is not allowed"):
        builder.add_header_variable("segy_file_header", data_type="U32")


def test_add_header_variable_invalid_data_type_raises() -> None:
    """Numeric data types are rejected cleanly by the model at build time."""
    builder = MDIODatasetBuilder("test_dataset")

    with pytest.raises(ValidationError):
        builder.add_header_variable("hdr", data_type="float32")  # type: ignore[arg-type]


def test_build_passes_header_variables_and_none_when_empty() -> None:
    """build() wires headers through; a builder without headers yields None, not []."""
    without_headers = MDIODatasetBuilder("test_dataset").add_dimension("inline", 4).build()
    with_headers = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_header_variable("segy_file_header", data_type="U1")
        .build()
    )

    assert without_headers.header_variables is None
    assert with_headers.header_variables is not None
    assert [header.name for header in with_headers.header_variables] == ["segy_file_header"]
    assert "headerVariables" in with_headers.model_dump(by_alias=True, exclude_none=True)
    assert "headerVariables" not in without_headers.model_dump(by_alias=True, exclude_none=True)


# --- to_xarray_dataset header pass ---


def test_to_xarray_dataset_scalar_header() -> None:
    """A scalar header becomes a rank-0 array with its attributes and long_name."""
    xr_ds = to_xarray_dataset(make_dataset_with_headers())
    header = xr_ds["segy_file_header"]

    assert header.dims == ()
    assert header.dtype == np.dtype("<U1")
    assert header.attrs == {"textHeader": "C01 EXAMPLE", "long_name": "SEG-Y file header"}


def test_to_xarray_dataset_shaped_header_uses_registered_dimensions() -> None:
    """A shaped header resolves its dimension labels against the dataset dimensions."""
    xr_ds = to_xarray_dataset(make_dataset_with_headers())
    header = xr_ds["trace_header"]

    assert header.dims == ("inline", "crossline")
    assert header.shape == (4, 5)
    assert header.attrs == {"trace_count": 2}


def test_to_xarray_dataset_header_has_no_physical_layout_metadata() -> None:
    """Header arrays carry no chunk-grid or compressor metadata."""
    xr_ds = to_xarray_dataset(make_dataset_with_headers())

    for name in ("segy_file_header", "trace_header"):
        header = xr_ds[name]
        assert "chunkGrid" not in header.attrs
        assert "compressor" not in header.attrs
        assert "chunks" not in header.encoding
        assert "compressors" not in header.encoding


def test_to_xarray_dataset_v240_header_is_void_dtype() -> None:
    """A V240 raw header maps to the numpy void dtype."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable("raw_trace_header", dimensions=("inline",), data_type=ScalarType.BYTES240)
        .build()
    )
    xr_ds = to_xarray_dataset(dataset)

    assert xr_ds["raw_trace_header"].dtype == np.dtype("V240")


def test_to_zarr_header_round_trip_has_no_curry_and_no_none_strings(tmp_path: Path) -> None:
    """Writing U/S/V240 headers to disk yields typed placeholders, not 'None'.

    Regression test: the header pass used to create its placeholders with
    ``fill_value=None``. For U/S dtypes, numpy casts None to the literal
    ``'None'`` string, which then persisted in the Zarr store; for V240, dask
    never materialized an array at all (a curry object that crashed to_zarr
    with ``AttributeError: 'curry' object has no attribute 'size'``).
    """
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .add_header_variable(
            "u_header",
            dimensions=("inline",),
            long_name="Textual header",
            data_type="U8",
            attributes={"encoding": "ascii"},
        )
        .add_header_variable("s_header", dimensions=("inline",), data_type="S8")
        .add_header_variable("v_header", dimensions=("inline",), data_type=ScalarType.BYTES240)
        .build()
    )

    xr_ds = to_xarray_dataset(dataset)
    output_path = f"{tmp_path}/header_round_trip.zarr"
    to_mdio(xr_ds, output_path=output_path, mode="w-", compute=True)

    reopened = open_mdio(output_path)

    # Dtypes survive: void for the raw header
    assert reopened["v_header"].dtype == np.dtype("V240")
    assert reopened["u_header"].dtype == np.dtype("<U8")
    assert reopened["s_header"].dtype == np.dtype("S8")

    # Contents are the typed fill values, never the 'None' string
    np.testing.assert_array_equal(reopened["u_header"].values, np.array(["", "", "", ""], dtype="<U8"))
    np.testing.assert_array_equal(reopened["s_header"].values, np.array([b"", b"", b"", b""], dtype="S8"))
    assert reopened["v_header"].values.tobytes() == b"\x00" * (4 * 240)

    # Metadata still lives in the attributes after the round trip
    assert reopened["u_header"].attrs["encoding"] == "ascii"
    assert reopened["u_header"].attrs["long_name"] == "Textual header"


def test_to_xarray_dataset_without_headers_unchanged() -> None:
    """Datasets without header variables gain no header arrays."""
    dataset = (
        MDIODatasetBuilder("test_dataset")
        .add_dimension("inline", 4)
        .add_variable("data", dimensions=("inline",), data_type=ScalarType.FLOAT32)
        .build()
    )
    xr_ds = to_xarray_dataset(dataset)

    assert list(xr_ds.data_vars) == ["data"]


def test_to_xarray_dataset_unresolvable_header_dimension_raises() -> None:
    """A header dimension label that no variable registered fails loudly."""
    dataset = Dataset(
        variables=[],
        metadata=DatasetMetadata(name="test_dataset", api_version="1.0.0", created_on="2024-01-01T00:00:00Z"),
        header_variables=[HeaderVariable(name="hdr", data_type="U16", dimensions=["ghost"])],
    )

    with pytest.raises(ValueError, match="'ghost' can't be resolved"):
        to_xarray_dataset(dataset)


def test_to_xarray_dataset_header_name_collision_raises() -> None:
    """A header variable colliding with a variable name fails loudly, never overwrites."""
    dataset = Dataset(
        variables=[
            Variable(
                name="hdr",
                data_type=ScalarType.FLOAT32,
                dimensions=[NamedDimension(name="inline", size=4)],
            ),
        ],
        metadata=DatasetMetadata(name="test_dataset", api_version="1.0.0", created_on="2024-01-01T00:00:00Z"),
        header_variables=[HeaderVariable(name="hdr", data_type="U16", dimensions=[])],
    )

    with pytest.raises(ValueError, match="collides with an existing variable"):
        to_xarray_dataset(dataset)


# --- JSON schema provenance ---


def test_model_json_schema_contains_header_variable_definitions() -> None:
    """The generated JSON schema carries the HeaderVariable defs and the root property."""
    schema = Dataset.model_validate(HEADER_ONLY_CREATION_JSON).model_json_schema()

    assert "HeaderVariable" in schema["$defs"]
    assert "HeaderVariableMetadata" in schema["$defs"]
    assert "headerVariables" in schema["properties"]
    assert schema["$defs"]["HeaderVariable"]["additionalProperties"] is False
