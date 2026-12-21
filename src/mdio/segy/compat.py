"""Generate SEG-Y spec MDIO backward compatibility.

We were limited to fixed field names and byte locations due to using the segyio library. Since
MDIO 0.8.0 we have a more powerful SEG-Y parser and it gives more flexibility. To support older
files, we need to open them with the old SEG-Y spec. This is where we define it.
"""

from __future__ import annotations

import logging
from importlib import metadata
from typing import TYPE_CHECKING

from packaging import version
from segy.alias.segyio import SEGYIO_BIN_FIELD_MAP
from segy.alias.segyio import SEGYIO_TRACE_FIELD_MAP
from segy.schema import HeaderField
from segy.schema import ScalarType
from segy.standards import SegyStandard
from segy.standards import get_segy_standard
from segy.standards.fields import binary

from mdio.exceptions import InvalidMDIOError

if TYPE_CHECKING:
    from segy.schema import SegySpec

MDIO_VERSION = metadata.version("multidimio")


logger = logging.getLogger(__name__)


def get_binary_fields() -> list[HeaderField]:
    """Generate binary header fields from equinor/segyio fields."""
    revision_field = binary.Rev1.SEGY_REVISION.model
    mdio_v0_bin_fields = []

    # Replace the split major/minor fields with the combined Rev 1 revision field.
    for alias, field in SEGYIO_BIN_FIELD_MAP.items():
        if alias == "SEGYRevision":
            mdio_v0_bin_fields.append(revision_field)
        elif alias != "SEGYRevisionMinor":
            mdio_v0_bin_fields.append(field.model)
    return mdio_v0_bin_fields


def get_trace_fields(version_str: str) -> list[HeaderField]:
    """Generate trace header fields.

    This part allows us to configure custom rules for different MDIO versions.

    For instance, since MDIO 0.8.0 we also save the unassigned parts of the trace header (after
    byte 233 / offset 232). To be able to ingest/export new MDIO files and also support exporting
    older MDIO files, we conditionally add the new field based on MDIO version specified above.

    Current rules:
    * mdio<=0.7.4 use the segyio mappings directly.
    * mdio>=0.8.0 adds an extra field to the end to fill the last 8 bytes

    Args:
        version_str: MDIO version to generate the trace fields for.

    Returns:
        List of header fields for specified MDIO version trace header encoding.
    """
    trace_fields = [field.model for field in SEGYIO_TRACE_FIELD_MAP.values()]
    version_obj = version.parse(version_str)
    if version_obj > version.parse("0.7.4"):
        first_unused_byte = max(field.range[1] for field in trace_fields)
        trace_fields.append(HeaderField(name="unassigned", byte=first_unused_byte, format=ScalarType.INT64))
    return trace_fields


def mdio_segy_spec(version_str: str | None = None) -> SegySpec:
    """Get a SEG-Y encoding spec for MDIO based on version."""
    version_str = MDIO_VERSION if version_str is None else version_str

    # Legacy MDIO uses the base SEG-Y layout without extended textual headers.
    spec = get_segy_standard(SegyStandard.REV0)
    spec.segy_standard = SegyStandard.CUSTOM
    spec.endianness = None
    spec.binary_header.fields = get_binary_fields()
    spec.trace.header.fields = get_trace_fields(version_str)
    return spec


def encode_segy_revision(binary_header: dict[str, int]) -> dict[str, int]:
    """Encode revision code to binary header.

    Packs ``segy_revision_major`` / ``segy_revision_minor`` into the single 16-bit
    ``segy_revision`` field used by rev 1-style specs (``(major << 8) | minor``). Only call
    this when the export spec declares the ``segy_revision`` field; rev 2+ specs declare
    major/minor separately and must keep those keys as-is.

    Args:
        binary_header: Dictionary representing the SEG-Y binary header. Contains keys for major
            and minor revision numbers.

    Returns:
        The updated binary header with the encoded revision.

    Raises:
        InvalidMDIOError: Raised when binary header in MDIO is broken.
    """
    major_key, minor_key = "segy_revision_major", "segy_revision_minor"

    try:
        major = binary_header.pop(major_key)
        minor = binary_header.pop(minor_key)
    except KeyError:
        msg = "Missing revision keys from binary header."
        logger.error(msg)
        raise InvalidMDIOError(msg) from KeyError

    code = (major << 8) | minor
    code_hex = f"0x{code:04x}"
    binary_header["segy_revision"] = code
    logger.info("Encoded revision %s.%s to code=%s ~ %s", major, minor, code, code_hex)
    return binary_header
