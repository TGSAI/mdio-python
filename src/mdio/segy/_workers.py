"""Low level workers for parsing and writing SEG-Y to Zarr."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from segy.arrays import HeaderArray
from zarr import open_group as zarr_open_group

from mdio.core.config import MDIOSettings
from mdio.core.indexing import ChunkIterator
from mdio.segy._shard_layout import ShardLayout
from mdio.segy._shard_writer import ShardColumn
from mdio.segy._stats import StatsAccumulator
from mdio.segy._stats import summarize_samples
from mdio.segy._trace_fetch import fetch_trace_headers
from mdio.segy._trace_fetch import fetch_traces
from mdio.segy.file import SegyFileArguments
from mdio.segy.file import SegyFileWrapper

if TYPE_CHECKING:
    from typing import Any

    from zarr import Array as zarr_Array
    from zarr import Group as zarr_Group
    from zarr.storage import ObjectStore as ZarrObjectStore

    from mdio.segy._shard_layout import ShardGeometry
    from mdio.segy._stats import ChunkStats


def scan_header_block(
    segy_file: SegyFileWrapper,
    trace_range: tuple[int, int],
    subset: tuple[str, ...] | None = None,
) -> HeaderArray:
    """Read, filter, and pack one range of trace headers from an open ``SegyFileWrapper``."""
    settings = MDIOSettings()

    # The regular SEG-Y indexer rejects empty slices. Decode an empty range for its dtype.
    if settings.cloud_native or trace_range[0] == trace_range[1]:
        trace_header = fetch_trace_headers(segy_file, trace_range)
    else:
        trace_header = segy_file.header[slice(*trace_range)]

    if subset is not None:
        # struct field selection needs a list, not a tuple; a subset is a tuple from the template.
        trace_header = trace_header[list(subset)]

    # Get non-void fields from dtype and copy to new array for memory efficiency
    dtype = trace_header.dtype
    new_dtype = np.dtype([(name, dtype[name]) for name in dtype.names or ()])

    # Keep even a single trace one-dimensional for assignment into the scan result.
    return HeaderArray(np.array(trace_header, dtype=new_dtype, ndmin=1))


def open_scan_file(config: SegyFileArguments) -> SegyFileWrapper:
    """Open the SEG-Y file once per header scanner."""
    return SegyFileWrapper(**config)


@dataclass(frozen=True, slots=True)
class TraceWorkerConfig:
    """Picklable per-ingest configuration passed once to each worker."""

    segy_file_kwargs: SegyFileArguments
    output_path: str | ZarrObjectStore[Any]
    storage_options: dict[str, Any] | None
    use_consolidated: bool
    data_variable_name: str
    grid_map: zarr_Array[Any]
    direct_write_layout: ShardGeometry | None


@dataclass(frozen=True, slots=True)
class _WorkerState:
    """Handles for a single trace worker."""

    segy_file: SegyFileWrapper
    data_array: zarr_Array[Any]
    header_array: zarr_Array[Any] | None
    raw_header_array: zarr_Array[Any] | None
    grid_map: zarr_Array[Any]
    shard_layout: ShardLayout | None


class _HeaderBuffers:
    """Buffer optional header arrays until the entire spatial region is written."""

    def __init__(self, state: _WorkerState, shape: tuple[int, ...]) -> None:
        self._state = state
        self.headers = None if state.header_array is None else np.full(shape, state.header_array.fill_value)
        self.raw_headers = None if state.raw_header_array is None else np.full(shape, state.raw_header_array.fill_value)

    def flush(self, spatial_slices: tuple[slice, ...]) -> None:
        """Write populated header buffers to their Zarr arrays."""
        if self._state.header_array is not None and self.headers is not None:
            self._state.header_array[spatial_slices] = self.headers
        if self._state.raw_header_array is not None and self.raw_headers is not None:
            self._state.raw_header_array[spatial_slices] = self.raw_headers


def build_trace_worker_state(
    config: TraceWorkerConfig,
    *,
    zarr_group: zarr_Group | None = None,
) -> _WorkerState:
    """Build trace-ingestion handles without mutating process-global threading settings.

    Args:
        config: Worker configuration describing input SEG-Y, output Zarr store, and grid map.
        zarr_group: Optional already-open Zarr group to reuse during in-process execution.

    Returns:
        Initialized :class:`_WorkerState`.

    """
    if zarr_group is None:
        zarr_group = zarr_open_group(
            config.output_path,
            mode="r+",
            storage_options=config.storage_options,
            use_consolidated=config.use_consolidated,
        )

    data_array = zarr_group.get_array(config.data_variable_name)
    shard_layout = None
    if config.direct_write_layout is not None:
        shard_layout = ShardLayout.open(data_array, config.direct_write_layout)
    return _WorkerState(
        segy_file=SegyFileWrapper(**config.segy_file_kwargs),
        data_array=data_array,
        header_array=zarr_group.get_array("headers") if "headers" in zarr_group else None,
        raw_header_array=zarr_group.get_array("raw_headers") if "raw_headers" in zarr_group else None,
        grid_map=config.grid_map,
        shard_layout=shard_layout,
    )


def run_trace_task(state: _WorkerState, region_slices: tuple[slice, ...]) -> ChunkStats | None:
    """Write a subset of traces from ``region_slices`` using an initialized :class:`_WorkerState`."""
    spatial_slices = region_slices[:-1]  # minus last (vertical) axis
    local_grid_map = np.asarray(state.grid_map[spatial_slices])

    # The dtype.max is the sentinel value for the grid map.
    # Normally, this is uint32, but some grids need to be promoted to uint64.
    not_null = local_grid_map != np.iinfo(local_grid_map.dtype).max
    if not not_null.any():
        return None

    # Dense writes consume one whole region; direct writes stream its inner spatial chunks.
    layout = state.shard_layout
    block_shape = local_grid_map.shape if layout is None else layout.spec.chunk_shape[:-1]
    writer = nullcontext() if layout is None else ShardColumn(layout, spatial_slices, state.data_array.shape[-1])
    buffers = _HeaderBuffers(state, local_grid_map.shape)
    stats = StatsAccumulator()
    with writer as column:
        for block in ChunkIterator(local_grid_map.shape, block_shape).iter_slices():
            mask = not_null[block]
            if not mask.any():
                continue
            order, traces, raw_headers = fetch_traces(
                state.segy_file, local_grid_map[block][mask], keep_raw_headers=buffers.raw_headers is not None
            )
            live = tuple(axis[order] for axis in np.nonzero(mask))
            if buffers.headers is not None:
                buffers.headers[block][live] = traces["header"]
            if buffers.raw_headers is not None and raw_headers is not None:
                buffers.raw_headers[block][live] = raw_headers
            samples = traces["data"]
            stats.add(summarize_samples(samples))
            if column is None:
                shape = tuple(s.stop - s.start for s in region_slices)
                dense = np.full(shape, state.data_array.fill_value, dtype=state.data_array.dtype)
                dense[live] = samples
                state.data_array[region_slices] = dense
            else:
                column.write(block, live, samples)
            del traces, samples, raw_headers

        if column is not None:
            column.flush()
    buffers.flush(spatial_slices)
    return stats.summary()
