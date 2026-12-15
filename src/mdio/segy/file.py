"""SEG-Y async file support and utilities."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
from typing import NotRequired
from typing import TypedDict

import fsspec
from fsspec.asyn import AsyncFileSystem
from fsspec.utils import get_protocol
from segy import SegyFile
from segy.config import SegyFileSettings

from mdio.segy._async import storage_loop
from mdio.segy._obstore import open_range_reader
from mdio.segy.scalar import _get_coordinate_scalar

if TYPE_CHECKING:
    from collections.abc import Buffer
    from collections.abc import Callable
    from collections.abc import Sequence
    from pathlib import Path

    from numpy import int32
    from numpy.typing import NDArray
    from obstore import Bytes
    from segy.config import SegyHeaderOverrides
    from segy.schema.segy import SegySpec


class SegyFileArguments(TypedDict):
    """Arguments to open SegyFile instance creation."""

    url: Path | str
    spec: SegySpec | None
    settings: SegyFileSettings | None
    header_overrides: SegyHeaderOverrides | None
    use_obstore: NotRequired[bool]


@dataclass
class SegyFileInfo:
    """SEG-Y file header information."""

    num_traces: int
    sample_labels: NDArray[int32]
    text_header: str
    binary_header_dict: dict[str, int]
    raw_binary_headers: bytes
    coordinate_scalar: int


class SegyFileWrapper(SegyFile):
    """SEG-Y file that can be instantiated side by side with Zarr for cloud access.

    This is a workaround for Zarr issues 3487 'Explicitly using fsspec and zarr FsspecStore causes
    RuntimeError "Task attached to a different loop"'

    # TODO (Dmitriy Repin): when Zarr issue 3487 is resolved, we can remove this workaround
    # https://github.com/zarr-developers/zarr-python/issues/3487

    Args:
        url: Path to the SEG-Y file.
        spec: SEG-Y specification.
        settings: SEG-Y settings.
        header_overrides: SEG-Y header overrides.
        use_obstore: Use direct range reads for bulk trace and cloud-native header scans.
    """

    def __init__(
        self,
        url: Path | str,
        spec: SegySpec | None = None,
        settings: SegyFileSettings | None = None,
        header_overrides: SegyHeaderOverrides | None = None,
        *,
        use_obstore: bool = False,
    ) -> None:
        fs_class = fsspec.get_filesystem_class(get_protocol(str(url)))
        if issubclass(fs_class, AsyncFileSystem):
            settings = settings or SegyFileSettings()
            options = {**(settings.storage_options or {}), "loop": storage_loop("segy")}
            settings = settings.model_copy(update={"storage_options": options})
        super().__init__(url=str(url), spec=spec, settings=settings, header_overrides=header_overrides)
        self._use_obstore = use_obstore

    @cached_property
    def obstore_reader(self) -> Callable[[list[int], list[int]], list[Bytes]] | None:
        """Open direct range access once, only in workers actually fetching traces."""
        return open_range_reader(self.fs, self.url) if self._use_obstore else None

    def read_ranges(self, starts: list[int], ends: list[int]) -> Sequence[Buffer]:
        """Fetch a batch of byte ranges using the resolved backend."""
        if self.obstore_reader is not None:
            return self.obstore_reader(starts, ends)
        blobs: list[bytes] = self.fs.cat_ranges([self.url] * len(starts), starts, ends, on_error="raise")
        return blobs


def get_segy_file_info(segy_file_kwargs: SegyFileArguments) -> SegyFileInfo:
    """Reads information from a SEG-Y file.

    Args:
        segy_file_kwargs: Arguments to open SegyFile instance.

    Returns:
        SegyFileInfo containing number of traces, sample labels, and header info.
    """
    segy_file = SegyFileWrapper(**segy_file_kwargs)
    num_traces = segy_file.num_traces
    sample_labels = segy_file.sample_labels

    text_header = segy_file.text_header

    # Get header information directly
    raw_binary_headers = segy_file.fs.read_block(
        fn=segy_file.url,
        offset=segy_file.spec.binary_header.offset,
        length=segy_file.spec.binary_header.itemsize,
    )

    # We read here twice, but it's ok for now. Only 400-bytes.
    binary_header_dict = segy_file.binary_header.to_dict()

    coordinate_scalar = _get_coordinate_scalar(segy_file)

    return SegyFileInfo(
        num_traces=num_traces,
        sample_labels=sample_labels,
        text_header=text_header,
        binary_header_dict=binary_header_dict,
        raw_binary_headers=raw_binary_headers,
        coordinate_scalar=coordinate_scalar,
    )
