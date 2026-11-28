"""Dataset model for MDIO V1."""

from typing import Any

from pydantic import AwareDatetime
from pydantic import Field
from pydantic import SerializerFunctionWrapHandler
from pydantic import model_serializer

from mdio.builder.schemas.base import BaseDataset
from mdio.builder.schemas.core import CamelCaseStrictModel
from mdio.builder.schemas.v1.variable import HeaderVariable
from mdio.builder.schemas.v1.variable import Variable


class DatasetMetadata(CamelCaseStrictModel):
    """Contains information about a dataset."""

    name: str = Field(..., description="Name or identifier for the dataset.")

    api_version: str = Field(
        ...,
        description="The version of the MDIO API that the dataset complies with.",
    )

    created_on: AwareDatetime = Field(
        ...,
        description=(
            "The timestamp indicating when the dataset was first created, "
            "including timezone information. Expressed in ISO 8601 format."
        ),
    )

    attributes: dict[str, Any] | None = Field(default=None, description="User defined attributes as key/value pairs.")

    crs: str | None = Field(
        default=None,
        description="Optional coordinate reference system identifier, e.g. 'EPSG:32610'.",
    )


class Dataset(BaseDataset):
    """Represents an MDIO v1 dataset.

    A dataset consists of variables and metadata, and optionally metadata-only
    header variables whose content lives in their attributes.
    """

    variables: list[Variable] = Field(..., description="Variables in MDIO dataset")
    metadata: DatasetMetadata = Field(..., description="Dataset metadata.")
    header_variables: list[HeaderVariable] | None = Field(
        default=None, description="Metadata-only header variables of the MDIO dataset."
    )

    @model_serializer(mode="wrap")
    def _serialize_without_null_header_variables(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Omit ``headerVariables`` instead of emitting a null sentinel.

        The strict C++ creation-JSON schema types the root ``headerVariables``
        property as an array with no null branch, so a dataset without header
        variables must serialize without the key. Serialization of the
        pre-existing ``variables`` and ``metadata`` fields is untouched.
        """
        dump = handler(self)
        if self.header_variables is None:
            dump.pop("headerVariables", None)
        return dump
