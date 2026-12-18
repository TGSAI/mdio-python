```{eval-rst}
:tocdepth: 2
```

```{currentModule} mdio.core.config

```

# Configuration

MDIO can be configured using environment variables to customize behavior for import, export,
and validation operations. These variables provide runtime control without requiring code changes.
You can find a summary of the available variables and their defaults below.

| **Variable**                          | **Type** | **Default**                      |
| ------------------------------------- | -------- | -------------------------------- |
| `MDIO__IMPORT__CPU_COUNT`             | `int`    | Number of logical CPUs available |
| `MDIO__EXPORT__CPU_COUNT`             | `int`    | Number of logical CPUs available |
| `MDIO__GRID__SPARSITY_RATIO_WARN`     | `float`  | `2.0`                            |
| `MDIO__GRID__SPARSITY_RATIO_LIMIT`    | `float`  | `10.0`                           |
| `MDIO__IMPORT__SAVE_SEGY_FILE_HEADER` | `int`    | `0`                              |
| `MDIO__IMPORT__CLOUD_NATIVE`          | `bool`   | `False`                          |
| `MDIO__IMPORT__RAW_HEADERS`           | `bool`   | `False`                          |
| `MDIO_IGNORE_CHECKS`                  | `bool`   | `False`                          |

## CPU and Performance

### `MDIO__EXPORT__CPU_COUNT`

Controls the number of CPUs used during SEG-Y export operations. Adjust this to balance
performance with system resource availability.

```shell
$ export MDIO__EXPORT__CPU_COUNT=8
$ mdio segy export input.mdio output.segy
```

### `MDIO__IMPORT__CPU_COUNT`

Controls the number of CPUs used during SEG-Y import operations. Higher values can
significantly speed up ingestion of large datasets.

```shell
$ export MDIO__IMPORT__CPU_COUNT=16
$ mdio segy import input.segy output.mdio --header-locations 189,193
```

## Grid Validation

### `MDIO__GRID__SPARSITY_RATIO_WARN`

Sparsity ratio threshold that triggers warnings during grid validation. The sparsity ratio
measures how sparse the trace grid is compared to a dense grid. Values above this threshold
will log warnings but won't prevent operations.

```shell
$ export MDIO__GRID__SPARSITY_RATIO_WARN=3.0
```

### `MDIO__GRID__SPARSITY_RATIO_LIMIT`

Sparsity ratio threshold that triggers errors and prevents operations. Use this to enforce
quality standards and prevent ingestion of excessively sparse datasets that may indicate
data quality issues.

```shell
$ export MDIO__GRID__SPARSITY_RATIO_LIMIT=15.0
```

## SEG-Y Processing

### Local and distributed SEG-Y export

`mdio_to_segy` accepts local or remote MDIO input, but the SEG-Y destination must
be a local path. Remote destinations raise `ValueError` before the input is opened.
The driver stages output beside the destination and checks its size against the
SEG-Y headers and selected live traces before atomically replacing the destination.
A failed export leaves an existing file intact.

`segy_to_mdio` marks a new store as incomplete until all samples, trace headers,
and statistics have been written. Both exporters reject an incomplete store.
If ingestion fails, re-ingest the source before exporting.

The optional `selection_mask` must match the spatial grid. Boolean `True` and
nonzero integer values select live traces.

`client=None` uses local threads even if a default Dask client is active. Passing
a `distributed.Client` runs both mask and trace computations on that client.

When passing a Dask `distributed.Client`, use a shared filesystem mounted at the
same absolute path on the driver and every worker. They need read and write access
to the output directory for the staged file and temporary trace blocks. Identically
named directories on separate local disks do not work.

### Experimental sharded I/O

Install `multidimio[sharding]` (also `cloud` for cloud filesystems). To use a
built-in template's suggested inner chunk and shard shapes, pass `sharded=True`
to `get_template()` (or call `template.use_sharded_layout()` on a direct template
instance), or set `full_chunk_shape` and `full_shard_shape` manually before
ingestion. For example, on a 3D post-stack volume, `sharded=True` selects
`(64, 64, 64)` chunks and `(256, 256, 256)` shards (64 chunks per shard).
Sharding requires Zarr v3.

```python
from mdio import mdio_to_segy, segy_to_mdio
from mdio.builder.template_registry import get_template

# Legacy chunked layout with fsspec (default)
legacy_template = get_template("PostStack3DTime")
segy_to_mdio(spec, legacy_template, segy_path, mdio_path)
mdio_to_segy(spec, mdio_path, out_segy)

# Suggested sharded + chunked layout with obstore
sharded_template = get_template("PostStack3DTime", sharded=True)
segy_to_mdio(spec, sharded_template, segy_path, mdio_path, client="obstore")
mdio_to_segy(spec, mdio_path, out_segy, client="obstore")
```

```{note}
The `sharded` parameter on `get_template()` / `TemplateRegistry.get()`, the
`use_sharded_layout()` helper, and the template `_default_sharded_chunk_shape` /
`_default_sharded_shard_shape` attributes are temporary transition helpers and
are expected to be removed as the new sharded pipelines stabilize.
```

If your template subclass overrides the `full_chunk_shape` getter, move the
ingestion layout to `configured_chunk_shape`. Return a size-independent tuple
with `-1` for full axes. Only the deprecated `build_dataset` method uses the
legacy getter. Assigning `template.full_chunk_shape` still works as before.

Pass `client="obstore"` to **both** `segy_to_mdio` and `mdio_to_segy` to use the
streaming paths. Sharding alone does not select them. For cloud benchmarks, also
set `MDIO__IMPORT__CLOUD_NATIVE=true` for batched header scans and
`MDIO__IMPORT__SAVE_SEGY_FILE_HEADER=1` to preserve the file headers for export.
Guard multiprocessing import and export calls in scripts with `if __name__ == "__main__":`.
Single-worker runs, interactive sessions, and daemon workers run sequentially in-process.
Forking after `obstore` is loaded is unsupported — always use `spawn` when creating your own
worker processes. As a best-effort guardrail, if MDIO detects a forked child that inherited an
initialized `obstore` runtime, it warns and falls back to fsspec, though this cannot prevent
deadlocks during `os.fork()` itself or forks that occur before MDIO is imported.

The direct reader reuses a store per worker. It reads exact byte ranges, bypassing
fsspec file caching. S3 connection and read timeouts map to obstore connection and
request timeouts; retries use obstore's backoff policy. In S3 `config_kwargs.retries`,
`max_attempts` counts retries and `total_max_attempts` includes the initial request
and takes precedence. Disabled timeouts, `max_pool_connections` and GCS `cloud`
or `cache` credentials cannot be translated faithfully and trigger a warning and
fallback to fsspec. Check for fallback warnings when timing runs.

Direct export requires POSIX `pwrite`. Windows and strict Zarr
missing-chunk reads (`array.read_missing_chunks=False`) use the standard exporter.
MDIO streams selected shard masks and offsets to a bounded worker queue. The
64 MiB mask planning window is a target, not a hard memory limit: if a whole
shard-aligned strip is larger, MDIO logs its size before reading it.

### `MDIO__IMPORT__SAVE_SEGY_FILE_HEADER`

**Accepted values:** `0`, `1`, `2`, `true`, `false`, `yes`, `no`, `on`, `off`

Controls preservation of the original SEG-Y textual file header during import.
The textual file header must be 40 lines of 80 printable characters per the
SEG-Y standard; lossy EBCDIC decoding can produce headers that violate this
layout. The variable selects how MDIO reacts:

| Value         | Behavior                                                                                                                                                              |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0` / `false` | Do not save SEG-Y file headers (default).                                                                                                                             |
| `1` / `true`  | Save SEG-Y file headers and raise `ValueError` if the text header is not exactly 40x80 ASCII-printable characters (rejects e.g. `U+FFFD` from a lossy EBCDIC decode). |
| `2`           | Save SEG-Y file headers; if the text header is malformed, log a warning and correct it (non-ASCII or non-printable characters become spaces and rows pad to 80x40).   |

```{note}
On export, `mdio_to_segy` always defensively validates the stored text header
and, if it cannot be re-encoded as ASCII (for example because the store was
written by an older version of MDIO that accepted lossy EBCDIC decodes),
repairs it on the fly and emits a warning. Re-ingest the source SEG-Y with
mode `1` or `2` to silence the warning permanently.
```

```shell
$ export MDIO__IMPORT__SAVE_SEGY_FILE_HEADER=1
$ mdio segy import input.segy output.mdio --header-locations 189,193
```

### `MDIO__IMPORT__CLOUD_NATIVE`

**Accepted values:** `true`, `false`, `1`, `0`, `yes`, `no`, `on`, `off`

Enables buffered reads during SEG-Y header scans to optimize performance when reading from or
writing to cloud object storage (S3, GCS, Azure). This mode balances bandwidth usage with read
latency by processing the file twice: first to determine optimal buffering, then to perform the
actual ingestion.

```{note}
This variable is designed for cloud storage I/O, regardless of where the compute is running.
```

**When to use:**

- Reading from cloud storage (e.g., `s3://bucket/input.segy`)
- Writing to cloud storage (e.g., `gs://bucket/output.mdio`)

**When to skip:**

- Local file paths on fast storage
- Very slow network connections where bandwidth is the primary bottleneck

```shell
$ export MDIO__IMPORT__CLOUD_NATIVE=true
$ mdio segy import s3://bucket/input.segy output.mdio --header-locations 189,193
```

## Development and Testing

### `MDIO_IGNORE_CHECKS`

**Accepted values:** `true`, `false`, `1`, `0`, `yes`, `no`, `on`, `off`

Bypasses validation checks during MDIO operations. This is primarily intended for development,
testing, or debugging scenarios where you need to work with non-standard data.

```{warning}
Disabling checks can lead to corrupted output or unexpected behavior. Only use this
when you understand the implications and are working in a controlled environment.
```

```shell
$ export MDIO_IGNORE_CHECKS=true
$ mdio segy import input.segy output.mdio --header-locations 189,193
```

## Deprecated Features

### `MDIO__IMPORT__RAW_HEADERS`

**Accepted values:** `true`, `false`, `1`, `0`, `yes`, `no`, `on`, `off`

```{warning}
This is a deprecated feature and is expected to be removed without warning in a future release.
```

## Configuration Best Practices

### Setting Multiple Variables

You can configure multiple environment variables at once:

```shell
# Set for current session
export MDIO__IMPORT__CPU_COUNT=16
export MDIO__GRID__SPARSITY_RATIO_LIMIT=15.0
export MDIO__IMPORT__CLOUD_NATIVE=true

# Run MDIO commands
mdio segy import input.segy output.mdio --header-locations 189,193
```

### Persistent Configuration

To make environment variables permanent, add them to your shell profile:

**Bash/Zsh:**

```shell
# Add to ~/.bashrc or ~/.zshrc
export MDIO__IMPORT__CPU_COUNT=16
export MDIO__IMPORT__CLOUD_NATIVE=true
```

**Windows:**

```console
# Set permanently in PowerShell (run as Administrator)
[System.Environment]::SetEnvironmentVariable('MDIO__IMPORT__CPU_COUNT', '16', 'User')
```

### Project-Specific Configuration

For project-specific settings, use a `.env` file with tools like `python-dotenv`:

```python
# example_import.py
from dotenv import load_dotenv
import mdio

load_dotenv()  # Load environment variables from .env file
# Your MDIO operations here
```

```shell
# .env file
MDIO__IMPORT__CPU_COUNT=16
MDIO__GRID__SPARSITY_RATIO_LIMIT=15.0
MDIO__IMPORT__CLOUD_NATIVE=true
```

## Reference

```{eval-rst}
.. autopydantic_model:: MDIOSettings
    :inherited-members: BaseSettings
```
