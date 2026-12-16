"""Shared helpers for unit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import zarr
from segy.factory import SegyFactory
from segy.schema import Endianness
from segy.schema import ScalarType as SegyScalarType
from segy.standards import get_segy_standard

if TYPE_CHECKING:
    from pathlib import Path

    from segy.schema import SegySpec


def zarr_attrs_tree(path: Path) -> dict[str, dict[str, object]]:
    """Return user attrs for the root group and every descendant node."""
    root = zarr.open_group(path.as_posix(), mode="r")
    tree: dict[str, dict[str, object]] = {"": dict(root.attrs)}
    for name, node in root.members(max_depth=None):
        tree[name] = dict(node.attrs)
    return tree


def write_test_segy(
    path: Path,
    *,
    endianness: Endianness = Endianness.BIG,
    data_format: SegyScalarType = SegyScalarType.FLOAT32,
    num_traces: int = 24,
    num_samples: int = 16,
) -> SegySpec:
    """Write a small deterministic SEG-Y file and return its ``SegySpec``."""
    spec = get_segy_standard(1.0)
    spec.endianness = endianness
    spec.trace.data.format = data_format
    factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=num_samples)

    headers = factory.create_trace_header_template(num_traces)
    rng = np.random.default_rng(7)
    samples = rng.uniform(-10.0, 10.0, size=(num_traces, num_samples)).astype(np.float32)
    headers["coordinate_scalar"] = -100
    for idx in range(num_traces):
        headers["inline"][idx] = 100 + idx // 6
        headers["crossline"][idx] = 200 + idx % 6

    with path.open("wb") as fp:
        fp.write(factory.create_textual_header())
        fp.write(factory.create_binary_header())
        fp.write(factory.create_traces(headers, samples))

    return spec
