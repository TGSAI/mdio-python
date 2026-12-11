"""Low level workers for parsing and writing SEG-Y to Zarr."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from segy import SegyFile
from segy.arrays import HeaderArray
from zarr import open_group as zarr_open_group

from mdio.constants import fill_value_map
from mdio.core.config import MDIOSettings
from mdio.core.indexing import ChunkIterator
from mdio.segy._pool import configure_worker_threading
from mdio.segy._shard_writer import ShardColumn
from mdio.segy._shard_writer import ShardLayout
from mdio.segy._stats import summarize_samples
from mdio.segy._trace_fetch import fetch_trace_headers
from mdio.segy._trace_fetch import fetch_traces
from mdio.segy.file import SegyFileArguments
from mdio.segy.file import SegyFileWrapper

if TYPE_CHECKING:
    from zarr import Array as zarr_Array

    from mdio.segy._stats import ChunkStats

logger = logging.getLogger(__name__)


# Per-worker handle initialized once by `header_scan_worker_init` so header scans reuse a single
# open SEG-Y handle (and its cloud connection pool / asyncio loop) across all trace blocks.
_header_scan_file: SegyFileWrapper | None = None


def header_scan_worker_init(segy_file_kwargs: SegyFileArguments) -> None:
    """Open the SEG-Y file once per header-scan worker process.

    Args:
        segy_file_kwargs: Arguments used to open the :class:`SegyFileWrapper` instance.
    """
    global _header_scan_file  # noqa: PLW0603
    _header_scan_file = SegyFileWrapper(**segy_file_kwargs)


def header_scan_worker(
    segy_file_kwargs: SegyFileArguments | None,
    trace_range: tuple[int, int],
    subset: tuple[str, ...] | None = None,
) -> HeaderArray:
    """Header scan worker.

    Reuses the per-process handle initialized by :func:`header_scan_worker_init` when running
    inside the header-scan pool; falls back to opening ``SegyFileWrapper`` when called directly.

    Args:
        segy_file_kwargs: Arguments to open SegyFile instance, or None when pre-initialized.
        trace_range: Tuple consisting of the trace ranges to read.
        subset: Tuple of header names to filter and keep.

    Returns:
        HeaderArray parsed from SEG-Y library.

    Raises:
        RuntimeError: If neither ``segy_file_kwargs`` nor prior worker initialization was provided.
    """
    settings = MDIOSettings()

    if _header_scan_file is not None:
        segy_file = _header_scan_file
    elif segy_file_kwargs is not None:
        segy_file = SegyFileWrapper(**segy_file_kwargs)
    else:
        msg = "header_scan_worker requires segy_file_kwargs or prior header_scan_worker_init()."
        raise RuntimeError(msg)

    if settings.cloud_native:
        trace_header = fetch_trace_headers(segy_file, trace_range)
    else:
        trace_header = segy_file.header[slice(*trace_range)]

    if subset is not None:
        # struct field selection needs a list, not a tuple; a subset is a tuple from the template.
        trace_header = trace_header[list(subset)]

    # Get non-void fields from dtype and copy to new array for memory efficiency
    fields = trace_header.dtype.fields
    non_void_fields = [(name, dtype) for name, (dtype, _) in fields.items()]
    new_dtype = np.dtype(non_void_fields)

    # Copy to non-padded memory, ndmin is to handle the case where there is 1 trace in block
    # (singleton) so we can concat and assign stuff later.
    trace_header = np.array(trace_header, dtype=new_dtype, ndmin=1)

    return HeaderArray(trace_header)  # wrap back so we can use aliases


@dataclass(frozen=True, slots=True)
class _WorkerState:
    """Per-process handles initialized once by :func:`trace_worker_init`."""

    segy_file: SegyFile
    data_array: zarr_Array
    header_array: zarr_Array | None
    raw_header_array: zarr_Array | None
    grid_map: zarr_Array
    shard_layout: ShardLayout | None


class _RegionBuffer:
    """Preallocated spatial buffer paired with its target Zarr array."""

    def __init__(self, array: zarr_Array, shape: tuple[int, ...]) -> None:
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


# Per-worker process state populated once by `trace_worker_init`. Keeping the SEG-Y handle,
# Zarr array handles, and the (compressed, in-memory) grid map here lets us pickle them a single
# time per worker via the pool initializer instead of once per submitted block.
_worker_state: _WorkerState | None = None


def trace_worker_init(  # noqa: PLR0913
    segy_file_kwargs: SegyFileArguments,
    output_path: str,
    storage_options: dict[str, object] | None,
    use_consolidated: bool,
    data_variable_name: str,
    grid_map: zarr_Array,
    blosc_threads: int = 1,
    use_obstore: bool = False,
) -> None:
    """Initialize per-process state for trace ingestion workers.

    Used as the `ProcessPoolExecutor` initializer so the SEG-Y file, Zarr output handles, and grid
    map are opened/transferred once per worker process rather than re-pickled for every block.

    Args:
        segy_file_kwargs: Arguments to open the SegyFile instance.
        output_path: POSIX path to the output MDIO Zarr store.
        storage_options: fsspec storage options for the output store.
        use_consolidated: Whether to open the group with consolidated metadata (Zarr V2).
        data_variable_name: Name of the data variable in the dataset.
        grid_map: Compressed in-memory Zarr array mapping live traces to their positions.
        blosc_threads: C-Blosc thread count per worker process (1 when unthrottled; >1 when spare
            CPU cores are available due to RAM-bounded or small-block worker counts).
        use_obstore: Whether to use experimental streaming ``obstore`` shard writes instead of
            standard fsspec/Zarr writes.

    Raises:
        RuntimeError: If ``use_obstore`` is True but ``data_variable_name`` does not resolve to an
            ``obstore``-eligible sharded Zarr v3 array.
    """
    global _worker_state  # noqa: PLW0603

    # Keep Zarr single-threaded and bound C-Blosc threads to the planner's per-worker budget so
    # MDIO__IMPORT__CPU_COUNT is honored without oversubscription or unpredictable memory usage.
    configure_worker_threading(blosc_threads)

    zarr_group = zarr_open_group(
        output_path,
        mode="r+",
        storage_options=storage_options,
        use_consolidated=use_consolidated,
    )

    data_array = zarr_group[data_variable_name]
    shard_layout: ShardLayout | None = None
    if use_obstore:
        shard_layout = ShardLayout.from_array(data_array)
        if shard_layout is None:
            msg = f"Expected obstore-eligible sharded Zarr v3 array for {data_variable_name!r} inside ingest worker."
            raise RuntimeError(msg)
    _worker_state = _WorkerState(
        segy_file=SegyFile(**segy_file_kwargs),
        data_array=data_array,
        header_array=zarr_group.get("headers"),
        raw_header_array=zarr_group.get("raw_headers"),
        grid_map=grid_map,
        shard_layout=shard_layout,
    )


def _write_sharded_region(
    state: _WorkerState,
    shard_layout: ShardLayout,
    spatial_slices: tuple[slice, ...],
    local_grid_map: np.ndarray,
    not_null: np.ndarray,
) -> list[ChunkStats]:
    """Read one spatial shard column by inner chunks, encode inline, and commit its time shards."""
    header_bufs = _HeaderBuffers(state, local_grid_map.shape)
    chunk_stats: list[ChunkStats] = []

    live_blocks = [
        block
        for block in ChunkIterator(shape=local_grid_map.shape, chunks=shard_layout.chunk_shape[:-1])
        if not_null[block].any()
    ]
    last_idx = len(live_blocks) - 1
    with ShardColumn(shard_layout, spatial_slices, state.data_array.shape[-1]) as column:
        for idx, block in enumerate(live_blocks):
            live_mask = not_null[block]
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
            block_stats = summarize_samples(samples)
            if block_stats is not None:
                chunk_stats.append(block_stats)
            column.write(block, live, samples, finalize=(idx == last_idx))
            del traces, samples, block_raw_headers

        column.flush()
    header_bufs.flush(spatial_slices)
    return chunk_stats


def trace_worker(region: dict[str, slice]) -> list[ChunkStats]:
    """Writes a subset of traces from a region of the dataset of Zarr file.

    Reads its shared inputs (SEG-Y handle, Zarr arrays, grid map) from the per-process state set up
    by `trace_worker_init`, so only the lightweight `region` is pickled per block.

    Args:
        region: Region of the dataset to write to.

    Returns:
        Per-chunk :class:`ChunkStats` list for order-independent merging across chunks.

    Raises:
        RuntimeError: If called before :func:`trace_worker_init`.
    """
    if _worker_state is None:
        msg = "trace_worker called before trace_worker_init."
        raise RuntimeError(msg)
    state = _worker_state

    region_slices = tuple(region.values())
    spatial_slices = region_slices[:-1]  # minus last (vertical) axis
    local_grid_map = state.grid_map[spatial_slices]

    # The dtype.max is the sentinel value for the grid map.
    # Normally, this is uint32, but some grids need to be promoted to uint64.
    not_null = local_grid_map != fill_value_map.get(local_grid_map.dtype.name)
    if not not_null.any():
        return []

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

    stats = summarize_samples(samples)
    return [stats] if stats is not None else []
