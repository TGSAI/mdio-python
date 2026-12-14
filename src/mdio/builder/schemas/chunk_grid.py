"""This module contains data models for Zarr's chunk grid."""

from __future__ import annotations

from pydantic import Field
from pydantic import model_validator

from mdio.builder.schemas.core import CamelCaseStrictModel


def resolve_chunk_shape(chunk_shape: tuple[int, ...], sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Substitute ``-1`` chunk extents with the corresponding full axis size.

    Args:
        chunk_shape: Configured chunk shape (may contain ``-1``).
        sizes: Actual dimension sizes.

    Returns:
        Resolved chunk shape with ``-1`` replaced by the corresponding axis size.

    Raises:
        ValueError: If ``chunk_shape`` and ``sizes`` have different ranks.
    """
    if len(chunk_shape) != len(sizes):
        msg = f"chunk_shape {chunk_shape} must match the rank of sizes {sizes}."
        raise ValueError(msg)
    return tuple(size if chunk_size == -1 else chunk_size for chunk_size, size in zip(chunk_shape, sizes, strict=True))


def validate_shape(
    shape: tuple[int, ...],
    label: str,
    *,
    expected_ndim: int | None = None,
    allow_placeholder: bool = False,
) -> None:
    """Validate rank and positive (or ``-1`` placeholder) entries for a chunk or shard shape.

    Args:
        shape: Shape tuple to validate.
        label: Field name used in error messages (e.g. ``"chunk_shape"`` or ``"shard_shape"``).
        expected_ndim: Optional expected number of dimensions.
        allow_placeholder: When True, ``-1`` is accepted as a full-axis placeholder.

    Raises:
        ValueError: If rank mismatches ``expected_ndim`` or any entry is invalid.
    """
    if expected_ndim is not None and len(shape) != expected_ndim:
        msg = f"{label} {shape} has {len(shape)} dimensions, expected {expected_ndim}."
        raise ValueError(msg)
    for size in shape:
        if size <= 0 and not (allow_placeholder and size == -1):
            allowed = "positive integers or -1" if allow_placeholder else "positive integers"
            msg = f"{label} {shape} must contain {allowed}."
            raise ValueError(msg)


def validate_chunk_and_shard_shapes(
    chunk_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    *,
    expected_ndim: int | None = None,
    allow_placeholder: bool = False,
) -> None:
    """Validate chunk and optional shard shapes with one canonical set of rules.

    Args:
        chunk_shape: Chunk shape along each dimension.
        shard_shape: Optional shard shape along each dimension, or ``None`` when disabled.
        expected_ndim: Optional expected rank (e.g. ``len(dimensions)``).
        allow_placeholder: When True, ``-1`` is accepted as a full-axis placeholder on either shape.

    Raises:
        ValueError: If ranks disagree, entries are invalid, or a concrete shard size is not a
            positive integer multiple of its concrete chunk size.
    """
    validate_shape(chunk_shape, "chunk_shape", expected_ndim=expected_ndim, allow_placeholder=allow_placeholder)
    if shard_shape is None:
        return
    if len(shard_shape) != len(chunk_shape):
        msg = f"shard_shape {shard_shape} must match the rank of chunk_shape {chunk_shape}."
        raise ValueError(msg)
    validate_shape(shard_shape, "shard_shape", allow_placeholder=allow_placeholder)
    for shard_size, chunk_size in zip(shard_shape, chunk_shape, strict=True):
        if chunk_size == -1 and shard_size > 0:
            msg = (
                f"shard_shape {shard_shape} cannot use concrete extent {shard_size} on an axis where "
                f"chunk_shape {chunk_shape} is -1 (full axis); use -1 for shard_shape on that axis."
            )
            raise ValueError(msg)
        if shard_size > 0 and chunk_size > 0 and shard_size % chunk_size != 0:
            msg = (
                f"shard_shape {shard_shape} must be a positive integer multiple of "
                f"chunk_shape {chunk_shape} on every axis "
                f"(offending pair: shard={shard_size}, chunk={chunk_size})."
            )
            raise ValueError(msg)


def _resolve_shard_shape(
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
    sizes: tuple[int, ...],
) -> tuple[int, ...] | None:
    """Substitute ``-1`` shard extents with full axis sizes rounded up to whole chunk multiples."""
    if shard_shape is None:
        return None
    if len(shard_shape) != len(chunk_shape) or len(shard_shape) != len(sizes):
        msg = f"shard_shape {shard_shape} must match the rank of chunk_shape {chunk_shape} and sizes {sizes}."
        raise ValueError(msg)
    return tuple(
        -(-size // chunk_size) * chunk_size if shard_size == -1 else shard_size
        for shard_size, chunk_size, size in zip(shard_shape, chunk_shape, sizes, strict=True)
    )


class RegularChunkShape(CamelCaseStrictModel):
    """Represents regular chunk sizes along each dimension."""

    chunk_shape: tuple[int, ...] = Field(..., description="Lengths of the chunk along each dimension of the array.")

    shard_shape: tuple[int, ...] | None = Field(
        default=None,
        description=(
            "Optional Zarr v3 shard (storage object) shape. When present, chunkShape becomes the "
            "inner read chunk and shardShape the storage object, packed via the sharding_indexed "
            "codec. Must be a positive integer multiple of chunkShape on every axis."
        ),
    )

    @model_validator(mode="after")
    def _validate_shapes(self) -> RegularChunkShape:
        """Validate concrete chunk_shape and optional shard_shape."""
        validate_chunk_and_shard_shapes(self.chunk_shape, self.shard_shape, allow_placeholder=False)
        return self


class RectilinearChunkShape(CamelCaseStrictModel):
    """Represents irregular chunk sizes along each dimension."""

    chunk_shape: tuple[tuple[int, ...], ...] = Field(
        ...,
        description="Lengths of the chunk along each dimension of the array.",
    )


class RegularChunkGrid(CamelCaseStrictModel):
    """Represents a rectangular and regularly spaced chunk grid."""

    name: str = Field(default="regular", description="The name of the chunk grid.")

    configuration: RegularChunkShape = Field(..., description="Configuration of the regular chunk grid.")

    @classmethod
    def resolved(
        cls,
        chunk_shape: tuple[int, ...],
        shard_shape: tuple[int, ...] | None,
        sizes: tuple[int, ...],
    ) -> RegularChunkGrid:
        """Build a validated :class:`RegularChunkGrid` with ``-1`` placeholders resolved against ``sizes``."""
        resolved_chunks = resolve_chunk_shape(chunk_shape, sizes)
        validate_chunk_and_shard_shapes(resolved_chunks, None, allow_placeholder=False)
        resolved_shards = _resolve_shard_shape(shard_shape, resolved_chunks, sizes)
        return cls(configuration=RegularChunkShape(chunk_shape=resolved_chunks, shard_shape=resolved_shards))


class RectilinearChunkGrid(CamelCaseStrictModel):
    """Represents a rectangular and irregularly spaced chunk grid."""

    name: str = Field(default="rectilinear", description="The name of the chunk grid.")

    configuration: RectilinearChunkShape = Field(..., description="Configuration of the irregular chunk grid.")
