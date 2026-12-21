"""Functions for doing blocked I/O from SEG-Y."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import zarr
from dask.array import Array
from dask.array import map_blocks
from psutil import virtual_memory
from zarr import open_group as zarr_open_group

from mdio.api.io import _zarr_target
from mdio.constants import SEGY_INGEST_INCOMPLETE
from mdio.constants import ZarrFormat
from mdio.core.config import MDIOSettings
from mdio.core.indexing import ChunkIterator
from mdio.core.indexing import chunk_count
from mdio.segy._pool import WORKER_BASE_BYTES
from mdio.segy._pool import PoolJob
from mdio.segy._pool import PoolPlan
from mdio.segy._pool import blosc_threads_per_worker
from mdio.segy._pool import iter_tasks
from mdio.segy._pool import memory_bounded_worker_count
from mdio.segy._shard_layout import ShardCodecSpec
from mdio.segy._shard_writer import ShardColumn
from mdio.segy._stats import StatsAccumulator
from mdio.segy._trace_fetch import FETCH_BATCH_BYTES
from mdio.segy._workers import TraceWorkerConfig
from mdio.segy._workers import build_trace_worker_state
from mdio.segy._workers import run_trace_task
from mdio.segy.creation import SegyPartRecord
from mdio.segy.creation import concat_files
from mdio.segy.creation import serialize_to_segy_stack
from mdio.segy.file import SegyFileWrapper
from mdio.segy.utilities import find_trailing_ones_index

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from segy import SegyFactory
    from zarr import Array as zarr_Array
    from zarr import Group as zarr_Group

    from mdio.api.io import MDIOStore
    from mdio.builder.schemas.v1.stats import SummaryStatistics
    from mdio.segy._shard_layout import ShardGeometry
    from mdio.segy.file import SegyFileArguments


@dataclass(frozen=True, slots=True)
class _IngestPlan:
    """Output tiling, execution policy and optional direct-write geometry for one ingestion."""

    worker_chunks: tuple[int, ...]
    pool: PoolPlan
    direct_write_layout: ShardGeometry | None


def _trace_read_bytes(traces: int, sample_bytes: int, trace_header_bytes: int) -> int:
    """Budget the in-place trace buffer and bounded read window."""
    size = traces * (sample_bytes + trace_header_bytes)
    return size + min(size, FETCH_BATCH_BYTES)


def _dense_worker_bytes(worker_block: tuple[int, ...], dtype: np.dtype[np.generic], trace_header_bytes: int) -> int:
    """Budget dense trace reads and Zarr writes, excluding shared region header buffers."""
    sample_bytes = worker_block[-1] * dtype.itemsize
    region_traces = prod(worker_block[:-1])
    read_bytes = _trace_read_bytes(region_traces, sample_bytes, trace_header_bytes)
    return WORKER_BASE_BYTES + read_bytes + 2 * region_traces * sample_bytes


def _direct_shard_worker_bytes(spec: ShardCodecSpec, worker_block: tuple[int, ...], trace_header_bytes: int) -> int:
    """Budget streaming trace reads and shard writes, excluding shared region header buffers."""
    n_samples = worker_block[-1]
    column_traces = prod(min(c, b) for c, b in zip(spec.chunk_shape[:-1], worker_block[:-1], strict=True))
    chunk_bytes = prod(spec.chunk_shape) * spec.dtype.itemsize
    n_time_shards = spec.num_time_shards(n_samples)
    # Raw and encoded indices coexist at flush for each time shard in the column.
    index_bytes = n_time_shards * (spec.raw_index_bytes + spec.expected_index_size)
    read_bytes = _trace_read_bytes(column_traces, n_samples * spec.dtype.itemsize, trace_header_bytes)
    # The reusable chunk and its encoded result can both be live while a writer is blocked.
    writer_bytes = ShardColumn.stream_buffer_bytes(n_time_shards) + index_bytes + 2 * chunk_bytes
    return WORKER_BASE_BYTES + writer_bytes + read_bytes


def _plan_ingest(  # noqa: PLR0913
    data_array: zarr_Array[Any],
    import_cpus: int,
    *,
    trace_header_bytes: int,
    buffered_header_bytes: int = 0,
    direct_shard_writes: bool = False,
    grid_map_bytes: int = 0,
) -> _IngestPlan:
    """Plan worker tiling and budget one compressed grid map per spawned worker."""
    shards = data_array.shards
    write_block = shards if shards is not None else data_array.chunks
    worker_chunks = (*write_block[:-1], data_array.shape[-1])  # un-chunk sample axis
    num_blocks = chunk_count(data_array.shape, worker_chunks)
    requested_workers = min(num_blocks, import_cpus)

    effective_block = tuple(min(b, s) for b, s in zip(worker_chunks, data_array.shape, strict=True))
    spec = ShardCodecSpec.from_array(data_array) if direct_shard_writes else None
    if spec is not None:
        worker_bytes = _direct_shard_worker_bytes(spec, effective_block, trace_header_bytes)
    else:
        worker_bytes = _dense_worker_bytes(effective_block, data_array.dtype, trace_header_bytes)
    # Both paths buffer the staged header arrays for the entire spatial region.
    worker_bytes += prod(effective_block[:-1]) * buffered_header_bytes
    num_workers = memory_bounded_worker_count(
        requested_workers,
        worker_bytes + grid_map_bytes,
        memory=virtual_memory(),
        label="SEG-Y import",
    )
    pool = PoolPlan(
        num_workers=num_workers,
        total=num_blocks,
        desc="Ingesting traces",
        blosc_threads=blosc_threads_per_worker(import_cpus, num_workers),
        unit="block" if shards is None else "shard",
    )
    return _IngestPlan(worker_chunks, pool, spec.geometry if spec is not None else None)


def _run_ingest_pool(
    plan: _IngestPlan,
    chunk_iter: ChunkIterator,
    config: TraceWorkerConfig,
    zarr_group: zarr_Group,
) -> SummaryStatistics:
    """Execute trace ingestion across spawned workers or sequentially in-process, folding stats."""
    stats = StatsAccumulator()
    job = PoolJob(config, build_trace_worker_state, run_trace_task)
    local = partial(build_trace_worker_state, config, zarr_group=zarr_group)
    for summary in iter_tasks(job, chunk_iter.iter_slices(), plan.pool, local_state=local):
        stats.add(summary)
    return stats.finalize()


def to_zarr(
    segy_file_kwargs: SegyFileArguments,
    output_path: MDIOStore,
    grid_map: zarr_Array[Any],
    data_variable_name: str,
    *,
    direct_shard_writes: bool = False,
) -> SummaryStatistics:
    """Blocked I/O from SEG-Y to a staged MDIO Zarr store.

    Args:
        segy_file_kwargs: SEG-Y file arguments.
        output_path: Output path or native Zarr store for the MDIO dataset.
        grid_map: Zarr array with grid map for the traces.
        data_variable_name: Name of the data variable in the dataset.
        direct_shard_writes: Request streaming writes independently of the SEG-Y reader backend.

    Returns:
        SummaryStatistics over finite, non-zero samples.

    """
    settings = MDIOSettings()

    zarr_format = zarr.config.get("default_zarr_format")
    use_consolidated = zarr_format == ZarrFormat.V2

    # Open zarr group once in main process (single source of truth for layout, planning, and stats).
    store, storage_options = _zarr_target(output_path)
    zarr_group = zarr_open_group(
        store,
        mode="r+",
        storage_options=storage_options,
        use_consolidated=use_consolidated,
    )
    data_array = zarr_group.get_array(data_variable_name)
    segy_spec = segy_file_kwargs["spec"] or SegyFileWrapper(**segy_file_kwargs).spec
    buffered_header_bytes = sum(
        header.dtype.itemsize
        for name in ("headers", "raw_headers")
        if isinstance(header := zarr_group.get(name), zarr.Array)
    )
    plan = _plan_ingest(
        data_array,
        settings.import_cpus,
        trace_header_bytes=segy_spec.trace.header.itemsize,
        buffered_header_bytes=buffered_header_bytes,
        direct_shard_writes=direct_shard_writes,
        grid_map_bytes=grid_map.nbytes_stored(),
    )
    chunk_iter = ChunkIterator(shape=data_array.shape, chunks=plan.worker_chunks)

    # Open the SEG-Y file, Zarr output handles, and transfer the compressed grid map once per worker
    # via the initializer. The grid map stays a compressed in-memory Zarr array and is sliced lazily
    # inside each worker, so we avoid both re-pickling per block and materializing the full dense map.
    worker_config = TraceWorkerConfig(
        segy_file_kwargs=segy_file_kwargs,
        output_path=store,
        storage_options=storage_options,
        use_consolidated=use_consolidated,
        data_variable_name=data_variable_name,
        grid_map=grid_map,
        direct_write_layout=plan.direct_write_layout,
    )
    final_stats = _run_ingest_pool(plan, chunk_iter, worker_config, zarr_group)

    # Publish completion only after all sample, header and statistics writes have succeeded.
    data_array.attrs["statsV1"] = final_stats.model_dump_json()
    zarr_group.attrs.pop(SEGY_INGEST_INCOMPLETE, None)
    if use_consolidated:
        zarr.consolidate_metadata(zarr_group.store)

    return final_stats


def segy_record_concat(
    block_records: NDArray[Any],
    file_root: str,
    block_info: dict[int, dict[str, Any]] | None = None,
) -> NDArray[Any]:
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

    dest_map: dict[Path, list[Path]] = {}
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
    block_io_records: Array = map_blocks(  # type: ignore[no-untyped-call]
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

        block_io_records = map_blocks(  # type: ignore[no-untyped-call]
            segy_record_concat,
            block_io_records.rechunk(new_chunks),  # type: ignore[no-untyped-call]
            file_root=file_root,
            drop_axis=-1,
            block_info=True,
            meta=meta,
        )

        non_consecutive_axes -= 1

    return block_io_records
