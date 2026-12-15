"""Low level workers for parsing and writing SEG-Y to Zarr."""

from __future__ import annotations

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
    output_path: str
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


class _RegionBuffer:
    """Preallocated spatial buffer paired with its target Zarr array."""

    def __init__(self, array: zarr_Array[Any], shape: tuple[int, ...]) -> None:
        self._array = array
        self._buf = np.full(shape, array.fill_value)

    def scatter(self, positions: np.ndarray | tuple[np.ndarray, ...], values: np.ndarray) -> None:
        """Scatter decoded values at ``positions`` into the region buffer."""
        self._buf[positions] = values

    def flush(self, spatial_slices: tuple[slice, ...]) -> None:
        """Write the populated buffer to the target Zarr array."""
        self._array[spatial_slices] = self._buf


class _HeaderBuffers:
    """Allocate, scatter, and flush optional header and raw-header buffers for one spatial region."""

    def __init__(self, state: _WorkerState, shape: tuple[int, ...]) -> None:
        self._headers = None if state.header_array is None else _RegionBuffer(state.header_array, shape)
        # NOTE: Raw headers are not intended to remain a feature of SEG-Y ingestion; remove once dropped.
        self._raw_headers = None if state.raw_header_array is None else _RegionBuffer(state.raw_header_array, shape)

    @property
    def want_raw_headers(self) -> bool:
        """Return True when the store has a ``raw_headers`` array to populate."""
        return self._raw_headers is not None

    def scatter(
        self,
        positions: np.ndarray | tuple[np.ndarray, ...],
        headers: np.ndarray,
        raw_headers: np.ndarray | None,
    ) -> None:
        """Write decoded headers (and optional raw headers) into the region buffers."""
        if self._headers is not None:
            self._headers.scatter(positions, headers)
        if self._raw_headers is not None and raw_headers is not None:
            self._raw_headers.scatter(positions, raw_headers)

    def flush(self, spatial_slices: tuple[slice, ...]) -> None:
        """Write populated header buffers to their Zarr arrays."""
        if self._headers is not None:
            self._headers.flush(spatial_slices)
        if self._raw_headers is not None:
            self._raw_headers.flush(spatial_slices)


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


def _write_sharded_region(
    state: _WorkerState,
    shard_layout: ShardLayout,
    spatial_slices: tuple[slice, ...],
    local_grid_map: np.ndarray,
    not_null: np.ndarray,
) -> ChunkStats | None:
    """Read one spatial shard column by inner chunks, encode inline, and commit its time shards."""
    header_bufs = _HeaderBuffers(state, local_grid_map.shape)
    stats = StatsAccumulator()

    with ShardColumn(shard_layout, spatial_slices, state.data_array.shape[-1]) as column:
        for block in ChunkIterator(local_grid_map.shape, shard_layout.spec.chunk_shape[:-1]).iter_slices():
            live_mask = not_null[block]
            if not live_mask.any():
                continue
            trace_indexes = local_grid_map[block][live_mask]
            order, traces, block_raw_headers = fetch_traces(
                state.segy_file,
                trace_indexes,
                keep_raw_headers=header_bufs.want_raw_headers,
            )
            live = tuple(axis[order] for axis in np.nonzero(live_mask))
            region_live = tuple(axis + s.start for axis, s in zip(live, block, strict=True))
            header_bufs.scatter(region_live, traces["header"], block_raw_headers)
            samples = traces["data"]
            stats.add(summarize_samples(samples))
            column.write(block, live, samples)
            del traces, samples, block_raw_headers

        column.flush()
    header_bufs.flush(spatial_slices)
    return stats.summary()


def run_trace_task(state: _WorkerState, region_slices: tuple[slice, ...]) -> ChunkStats | None:
    """Write a subset of traces from ``region_slices`` using an initialized :class:`_WorkerState`."""
    spatial_slices = region_slices[:-1]  # minus last (vertical) axis
    local_grid_map = np.asarray(state.grid_map[spatial_slices])

    # The dtype.max is the sentinel value for the grid map.
    # Normally, this is uint32, but some grids need to be promoted to uint64.
    not_null = local_grid_map != np.iinfo(local_grid_map.dtype).max
    if not not_null.any():
        return None

    if state.shard_layout is not None:
        return _write_sharded_region(state, state.shard_layout, spatial_slices, local_grid_map, not_null)

    full_shape = tuple(s.stop - s.start for s in region_slices)
    header_shape = tuple(s.stop - s.start for s in spatial_slices)

    header_bufs = _HeaderBuffers(state, header_shape)
    order, traces, raw_headers = fetch_traces(
        state.segy_file,
        local_grid_map[not_null],
        keep_raw_headers=header_bufs.want_raw_headers,
    )
    live = tuple(axis[order] for axis in np.nonzero(not_null))
    header_bufs.scatter(live, traces["header"], raw_headers)
    header_bufs.flush(spatial_slices)

    samples = traces["data"]
    tmp_samples = np.full(full_shape, state.data_array.fill_value, dtype=state.data_array.dtype)
    tmp_samples[live] = samples
    state.data_array[region_slices] = tmp_samples

    return summarize_samples(samples)
