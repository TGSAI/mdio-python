"""Functions for doing blocked I/O from SEG-Y."""

from __future__ import annotations

import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import zarr
from dask.array import Array
from dask.array import map_blocks
from psutil import virtual_memory
from tqdm.auto import tqdm
from zarr import open_group as zarr_open_group

from mdio.api.io import _normalize_storage_options
from mdio.constants import OBSTORE_CLIENT
from mdio.constants import ZarrFormat
from mdio.core.config import MDIOSettings
from mdio.core.indexing import ChunkIterator
from mdio.segy._shard_writer import SHARD_STREAM_BUFFER_BYTES
from mdio.segy._shard_writer import ShardLayout
from mdio.segy._shard_writer import require_obstore
from mdio.segy._stats import StatsAccumulator
from mdio.segy._trace_fetch import FETCH_BATCH_REQUESTS
from mdio.segy._trace_fetch import FETCH_REQUEST_BYTES
from mdio.segy._workers import trace_worker
from mdio.segy._workers import trace_worker_init
from mdio.segy.creation import SegyPartRecord
from mdio.segy.creation import concat_files
from mdio.segy.creation import serialize_to_segy_stack
from mdio.segy.utilities import find_trailing_ones_index

if TYPE_CHECKING:
    from typing import Literal

    from numpy.typing import NDArray
    from segy import SegyFactory
    from upath import UPath
    from xarray import Dataset as xr_Dataset
    from zarr import Array as zarr_Array

    from mdio.builder.schemas.v1.stats import SummaryStatistics
    from mdio.segy.file import SegyFileArguments

logger = logging.getLogger(__name__)

# Memory estimation constants for bounding sharded worker concurrency against host RAM.
_WORKER_BASE_BYTES = 256 * 1024**2
_TRACE_HEADER_BYTES = 240
_WORKER_MEMORY_TOTAL_FRACTION = 0.75
_WORKER_MEMORY_AVAILABLE_FRACTION = 0.9
# Cap per-worker C-Blosc thread count when spare CPU cores are assigned to RAM-throttled workers.
_MAX_BLOSC_THREADS_PER_WORKER = 4


@dataclass(frozen=True, slots=True)
class _IngestPlan:
    """Resolved worker tiling, concurrency, and per-worker Blosc threading for one ``to_zarr`` run."""

    worker_chunks: tuple[int, ...]
    num_blocks: int
    num_workers: int
    blosc_threads: int
    unit: Literal["block", "shard"]
    use_obstore: bool = False


def _direct_shard_worker_bytes(
    worker_block: tuple[int, ...],
    dtype: np.dtype[np.generic],
    inner_chunks: tuple[int, ...],
    shards: tuple[int, ...],
) -> int:
    """Estimate peak resident bytes of a worker streaming shards through ``ShardColumn``.

    Because ``ShardColumn`` streams encoded inner chunks straight into ``obstore`` writers as each
    spatial block is read, persistent shard-buffer memory is bounded by one ``obstore`` part buffer
    per active time shard rather than the full shard column's compressed data.
    """
    n_samples = int(worker_block[-1])
    trace_bytes = n_samples * dtype.itemsize + _TRACE_HEADER_BYTES
    region_traces = int(np.prod(worker_block[:-1], dtype=np.int64))
    column_traces = int(np.prod(inner_chunks[:-1], dtype=np.int64))
    chunk_bytes = int(np.prod(inner_chunks, dtype=np.int64)) * dtype.itemsize
    n_time_shards = -(-n_samples // shards[-1])
    stream_buffer_bytes = n_time_shards * SHARD_STREAM_BUFFER_BYTES
    header_bytes = 2 * region_traces * _TRACE_HEADER_BYTES
    read_phase_bytes = column_traces * trace_bytes + min(
        column_traces * trace_bytes,
        FETCH_BATCH_REQUESTS * FETCH_REQUEST_BYTES,
    )
    return _WORKER_BASE_BYTES + stream_buffer_bytes + header_bytes + chunk_bytes + read_phase_bytes


def _dense_worker_bytes(worker_block: tuple[int, ...], dtype: np.dtype[np.generic]) -> int:
    """Estimate peak resident bytes of a worker writing a full dense shard through Zarr."""
    n_samples = int(worker_block[-1])
    trace_bytes = n_samples * dtype.itemsize + _TRACE_HEADER_BYTES
    region_traces = int(np.prod(worker_block[:-1], dtype=np.int64))
    region_data_bytes = region_traces * n_samples * dtype.itemsize
    fetch_window_bytes = min(region_traces * trace_bytes, FETCH_BATCH_REQUESTS * FETCH_REQUEST_BYTES)
    # In-place fetch_traces buffer + bounded cat_ranges window + dense Zarr write (~2x).
    return _WORKER_BASE_BYTES + region_traces * trace_bytes + fetch_window_bytes + 2 * region_data_bytes


def _memory_bounded_worker_count(requested_workers: int, worker_bytes: int) -> int:
    """Bound sharded worker processes so their estimated resident memory fits on the host."""
    memory = virtual_memory()
    budget = min(
        int(memory.total * _WORKER_MEMORY_TOTAL_FRACTION),
        int(memory.available * _WORKER_MEMORY_AVAILABLE_FRACTION),
    )
    worker_count = max(1, min(requested_workers, budget // worker_bytes))
    if worker_count < requested_workers:
        logger.warning(
            "Reduced sharded import workers from %s to %s to keep estimated memory within %s bytes.",
            requested_workers,
            worker_count,
            budget,
        )
    return worker_count


def _blosc_threads_per_worker(import_cpus: int, num_workers: int) -> int:
    """Assign spare CPU cores to C-Blosc compression without exceeding ``import_cpus``."""
    return min(_MAX_BLOSC_THREADS_PER_WORKER, max(1, import_cpus // max(1, num_workers)))


def _plan_ingest(
    data_array: zarr_Array,
    import_cpus: int,
    *,
    use_obstore: bool = False,
) -> _IngestPlan:
    """Compute worker tiling and RAM-bounded concurrency from the target Zarr array.

    Both the parent planner and spawned workers evaluate :meth:`ShardLayout.try_from_array` against
    the same immutable store metadata when ``use_obstore=True``, so the worker execution strategy
    matches the memory estimate used here.
    """
    if use_obstore:
        require_obstore()

    shards = data_array.shards
    write_block = shards if shards is not None else data_array.chunks
    worker_chunks = (*write_block[:-1], data_array.shape[-1])  # un-chunk sample axis
    num_blocks = int(ChunkIterator(shape=data_array.shape, chunks=worker_chunks).num_chunks)
    requested_workers = min(num_blocks, import_cpus)

    if shards is None:
        if use_obstore:
            logger.warning(
                "Experimental 'obstore' ingestion is not yet supported for unsharded arrays "
                "(we are working on this implementation); falling back to standard fsspec/Zarr writes."
            )
        return _IngestPlan(
            worker_chunks=worker_chunks,
            num_blocks=num_blocks,
            num_workers=requested_workers,
            blosc_threads=_blosc_threads_per_worker(import_cpus, requested_workers),
            unit="block",
            use_obstore=False,
        )

    effective_block = tuple(min(b, s) for b, s in zip(worker_chunks, data_array.shape, strict=True))
    shard_layout = ShardLayout.try_from_array(data_array) if use_obstore else None
    if shard_layout is not None:
        worker_bytes = _direct_shard_worker_bytes(
            effective_block,
            data_array.dtype,
            inner_chunks=tuple(data_array.chunks),
            shards=tuple(shards),
        )
    else:
        worker_bytes = _dense_worker_bytes(effective_block, data_array.dtype)
    num_workers = _memory_bounded_worker_count(requested_workers, worker_bytes)
    return _IngestPlan(
        worker_chunks=worker_chunks,
        num_blocks=num_blocks,
        num_workers=num_workers,
        blosc_threads=_blosc_threads_per_worker(import_cpus, num_workers),
        unit="shard",
        use_obstore=shard_layout is not None,
    )


def _run_ingest_pool(
    plan: _IngestPlan,
    chunk_iter: ChunkIterator,
    initargs: tuple[object, ...],
) -> SummaryStatistics:
    """Execute trace ingestion across spawned worker processes and fold summary statistics."""
    # For Unix async writes with s3fs/fsspec & multiprocessing, use 'spawn' instead of default
    # 'fork' to avoid deadlocks on cloud stores. Slower but necessary. Default on Windows.
    context = mp.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=plan.num_workers,
        mp_context=context,
        initializer=trace_worker_init,
        initargs=initargs,
    )
    try:
        futures = [executor.submit(trace_worker, region) for region in chunk_iter]

        iterable = tqdm(
            as_completed(futures),
            total=plan.num_blocks,
            unit=plan.unit,
            desc="Ingesting traces",
        )
        # Stream compact per-chunk summaries into StatsAccumulator (16 bytes/chunk, folded once
        # with math.fsum so results are independent of completion order for a given chunk layout).
        stats = StatsAccumulator()
        for future in iterable:
            for chunk_stat in future.result():
                stats.add(chunk_stat)

        return stats.finalize()
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


def to_zarr(  # noqa: PLR0913
    segy_file_kwargs: SegyFileArguments,
    output_path: UPath,
    grid_map: zarr_Array,
    dataset: xr_Dataset,
    data_variable_name: str,
    client: Literal["obstore"] | None = None,
) -> SummaryStatistics:
    """Blocked I/O from SEG-Y to chunked `xarray.Dataset`.

    Args:
        segy_file_kwargs: SEG-Y file arguments.
        output_path: Output universal path for the output MDIO dataset.
        grid_map: Zarr array with grid map for the traces.
        dataset: Handle for xarray.Dataset we are writing trace data
        data_variable_name: Name of the data variable in the dataset.
        client: Storage backend client. ``None`` uses standard fsspec/Zarr writes; ``"obstore"``
            opts into experimental direct streaming ``obstore`` shard writes.

    Returns:
        SummaryStatistics over all ingested non-zero samples.

    Raises:
        ValueError: If ``client`` is not ``None`` or ``"obstore"``.
    """
    if client is not None and client != OBSTORE_CLIENT:
        msg = f"Unsupported client {client!r}. Expected None or {OBSTORE_CLIENT!r}."
        raise ValueError(msg)

    settings = MDIOSettings()
    data = dataset[data_variable_name]

    zarr_format = zarr.config.get("default_zarr_format")
    use_consolidated = zarr_format == ZarrFormat.V2

    # Open zarr group once in main process (single source of truth for layout, planning, and stats).
    storage_options = _normalize_storage_options(output_path)
    zarr_group = zarr_open_group(
        output_path.as_posix(),
        mode="r+",
        storage_options=storage_options,
        use_consolidated=use_consolidated,
    )
    data_array = zarr_group[data_variable_name]
    plan = _plan_ingest(data_array, settings.import_cpus, use_obstore=(client == OBSTORE_CLIENT))
    chunk_iter = ChunkIterator(shape=data_array.shape, chunks=plan.worker_chunks, dim_names=data.dims)

    # Open the SEG-Y file, Zarr output handles, and transfer the compressed grid map once per worker
    # via the initializer. The grid map stays a compressed in-memory Zarr array and is sliced lazily
    # inside each worker, so we avoid both re-pickling per block and materializing the full dense map.
    initargs = (
        segy_file_kwargs,
        output_path.as_posix(),
        storage_options,
        use_consolidated,
        data_variable_name,
        grid_map,
        plan.blosc_threads,
        plan.use_obstore,
    )
    final_stats = _run_ingest_pool(plan, chunk_iter, initargs)

    # Update statistics using the already-open zarr group
    # Xarray doesn't directly support incremental attribute updates when appending to an existing Zarr store.
    # HACK: We will update the array attribute using zarr's API directly.
    attr_json = final_stats.model_dump_json()
    zarr_group[data_variable_name].attrs.update({"statsV1": attr_json})

    if zarr.config.get("default_zarr_format") == ZarrFormat.V2:
        zarr.consolidate_metadata(zarr_group.store)

    return final_stats


def segy_record_concat(
    block_records: NDArray,
    file_root: str,
    block_info: dict | None = None,
) -> NDArray:
    """Concatenate partial ordered SEG-Y blocks on disk.

    It will take an ND array SegyPartRecords. Goal is to preserve the global order of traces when
    merging files. Order is assumed to be correct at the block level (last dimension).

    Args:
        block_records: Array indicating block file records.
        file_root: Root directory to write partial SEG-Y files.
        block_info: Dask map_blocks reserved kwarg for block indices / shape etc.

    Returns:
        Concatenated SEG-Y block records.

    Raises:
        ValueError: If required `block_info` is not provided.
    """
    if block_info is None:
        msg = "block_info is required for global index computation."
        raise ValueError(msg)

    if np.count_nonzero(block_records) == 0:
        return np.zeros_like(block_records, shape=block_records.shape[:-1])

    info = block_info[0]

    block_start = [loc[0] for loc in info["array-location"]]

    record_shape = block_records.shape[:-1]
    records_metadata = np.zeros(shape=record_shape, dtype=object)

    dest_map = {}
    for rec_index in np.ndindex(record_shape):
        rec_blocks = block_records[rec_index]

        if np.count_nonzero(rec_blocks) == 0:
            continue

        global_index = tuple(block_start[i] + rec_index[i] for i in range(len(record_shape)))
        record_id_str = "/".join(map(str, global_index))
        record_file_path = Path(file_root) / f"{record_id_str}.bin"

        records_metadata[rec_index] = SegyPartRecord(
            path=record_file_path,
            index=global_index,
        )

        if record_file_path not in dest_map:
            dest_map[record_file_path] = []

        for block in rec_blocks:
            if block == 0:
                continue
            dest_map[record_file_path].append(block.path)

    for dest_path, source_paths in dest_map.items():
        concat_files([dest_path] + source_paths)

    return records_metadata


def to_segy(
    samples: Array,
    headers: Array,
    live_mask: Array,
    segy_factory: SegyFactory,
    file_root: str,
) -> Array:
    r"""Convert MDIO blocks to SEG-Y parts.

    Blocks are written out in parallel via multiple workers, and then adjacent blocks are tracked
    and merged on disk via the `segy_trace_concat` function. The adjacent are hierarchically
    merged, and it preserves order.

    Assume array with shape (4, 3, 2) with chunk sizes (1, 1, 2). The chunk indices for this
    array would be:

    (0, 0, 0) (0, 1, 0) (0, 2, 0)
    (1, 0, 0) (1, 1, 0) (1, 2, 0)
    (2, 0, 0) (2, 1, 0) (2, 2, 0)
    (3, 0, 0) (3, 1, 0) (3, 2, 0)

    Let's rename them to this for convenience:

    a b c
    d e f
    g h i
    j k l

    The tree gets formed this way:
    a b c d e f g h i
    \/  | \/  | \/  |
    ab  c de  f gh  i
      \/    \/    \/
     abc   def   ghi

    During all the processing here, we keep track of logical indices of chunks and written files
    so we can correctly combine them. The above algorithm generalizes to higher dimensions.

    Args:
        samples: Sample array.
        headers: Header array.
        live_mask: Live mask array.
        segy_factory: A SEG-Y factory configured to write out with user params.
        file_root: Root directory to write partial SEG-Y files.

    Returns:
        Array containing live (written) status of final flattened SEG-Y blocks.
    """
    # Calculate axes with only one chunk to be reduced
    num_blocks = samples.numblocks
    non_consecutive_axes = find_trailing_ones_index(num_blocks)
    reduce_axes = tuple(i for i in range(non_consecutive_axes - 1, len(num_blocks)) if num_blocks[i] == 1)

    # Append headers, and write block as stack of SEG-Ys (full sample dim).
    # Output is N-1 dimensions. We merged headers + samples to new dtype.
    meta = np.empty((1,), dtype=object)
    block_io_records = map_blocks(
        serialize_to_segy_stack,
        samples,
        headers[..., None],  # pad sample dim
        live_mask[..., None],  # pad sample dim
        record_ndim=non_consecutive_axes,
        file_root=file_root,
        segy_factory=segy_factory,
        drop_axis=reduce_axes,
        block_info=True,
        meta=meta,
    )

    # Recursively combine SEG-Y files from fastest consecutive dimension to first dimension.
    # End result will be the blocks with the size of the outermost dimension in ascending order.
    while non_consecutive_axes > 1:
        current_chunks = block_io_records.chunks

        prefix_dim = non_consecutive_axes - 1
        prefix_chunks = current_chunks[:prefix_dim]
        new_chunks = prefix_chunks + (-1,) * (len(current_chunks) - prefix_dim)

        block_io_records = map_blocks(
            segy_record_concat,
            block_io_records.rechunk(new_chunks),
            file_root=file_root,
            drop_axis=-1,
            block_info=True,
            meta=meta,
        )

        non_consecutive_axes -= 1

    return block_io_records
