"""Reading strips of images on several threads."""

from __future__ import annotations

import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from ._mojo_backend import read_kernel
from .header import LZW, NONE

if TYPE_CHECKING:
    from collections.abc import Callable

    from .header import Layout

#: Bytes of an image, unpacked, that one thread reads at a time, if its strips
#: aren't larger.
_CHUNK = 1 << 20
_MAX_THREADS = 16


def default_threads() -> int:
    """The CPUs this process may run on, or 16 if there are more."""
    if hasattr(os, "sched_getaffinity"):
        return min(_MAX_THREADS, len(os.sched_getaffinity(0)))
    return min(_MAX_THREADS, os.cpu_count() or 1)


def _table(layout: Layout, start: int, stop: int) -> np.ndarray:
    """The strips of pages `start` to `stop`.

    One per row: the byte that it starts at, its bytes in the file, the place of its
    first value in the output, and how many values it has.
    """
    offsets = layout.offsets[start:stop]
    counts = layout.byte_counts[start:stop]
    rows, width = layout.rows_per_strip, layout.width
    row_bytes = width * layout.stored.itemsize
    if layout.compression == NONE and np.all(
        offsets[:, 1:] == offsets[:, :-1] + counts[:, :-1]
    ):
        # each image is in one piece: cut it into strips that suit the threads
        rows = min(max(1, _CHUNK // row_bytes), layout.height)
        first_rows = np.arange(0, layout.height, rows)
        offsets = offsets[:, :1] + first_rows * row_bytes
    n_strips = offsets.shape[1]
    first_rows = np.arange(n_strips) * rows
    n_rows = np.minimum(rows, layout.height - first_rows)
    if layout.compression == NONE:
        counts = np.broadcast_to(n_rows * row_bytes, offsets.shape)
    pages = np.arange(len(offsets))[:, None] * layout.height
    table = np.empty((offsets.size, 4), np.int64)
    table[:, 0] = offsets.reshape(-1)
    table[:, 1] = counts.reshape(-1)
    table[:, 2] = ((pages + first_rows) * width).reshape(-1)
    table[:, 3] = np.broadcast_to(n_rows * width, offsets.shape).reshape(-1)
    return table


def read_pages(
    fd: int, layout: Layout, start: int, stop: int, dtype: np.dtype, threads: int
) -> np.ndarray:
    """Read pages `start` to `stop` as `dtype`: [page, y, x]."""
    out = np.empty((stop - start, layout.height, layout.width), dtype)
    table = _table(layout, start, stop)
    if len(table) == 0:
        return out
    stored = layout.stored.newbyteorder("=")
    kernel = None
    if dtype in (stored, np.float32):
        kernel = read_kernel()

    read: Callable[[int, int], int]
    if kernel is not None:

        def read(first: int, last: int) -> int:
            args = (stored.name, dtype != stored, fd, table.ctypes.data, first, last)
            packing = (layout.compression, layout.differences)
            swap = not layout.stored.isnative
            return int(kernel((*args, *packing, swap, layout.width, out.ctypes.data)))

    else:

        def read(first: int, last: int) -> int:
            for i in range(first, last):
                if not _read_strip(fd, layout, table[i], out.reshape(-1)):
                    return i
            return -1

    strip_bytes = int(table[:, 3].max()) * stored.itemsize
    at_once = max(1, _CHUNK // strip_bytes)
    firsts = range(0, len(table), at_once)
    if threads == 1 or len(firsts) == 1:
        results = [read(0, len(table))]
    else:
        with ThreadPoolExecutor(min(threads, len(firsts))) as pool:
            ranges = [(i, min(i + at_once, len(table))) for i in firsts]
            results = list(pool.map(lambda both: read(*both), ranges))
    for damaged in results:
        if damaged >= 0:
            page = start + int(table[damaged, 2]) // (layout.height * layout.width)
            raise ValueError(f"image {page} is damaged, or cut short")
    return out


def _read_strip(fd: int, layout: Layout, entry: np.ndarray, out: np.ndarray) -> bool:
    """Read one strip without the kernels; False if it is damaged."""
    offset, n_packed, first, count = (int(value) for value in entry)
    size = count * layout.stored.itemsize
    if hasattr(os, "pread"):
        packed = b""
        while len(packed) < n_packed:
            piece = os.pread(fd, n_packed - len(packed), offset + len(packed))
            if not piece:
                return False
            packed += piece
    else:  # Windows, where one thread reads
        os.lseek(fd, offset, os.SEEK_SET)
        packed = os.read(fd, n_packed)
    try:
        if layout.compression == NONE:
            raw = packed
        elif layout.compression == LZW:
            import imagecodecs  # slow to import, and only needed without Mojo

            raw = bytes(imagecodecs.lzw_decode(packed))
        else:
            raw = zlib.decompress(packed)
    except (RuntimeError, zlib.error):  # imagecodecs' errors are RuntimeErrors
        return False
    if len(raw) < size:
        return False
    values = np.frombuffer(raw, layout.stored, count)
    if layout.differences:
        # as integers that wrap around
        bits = np.dtype(f"{layout.stored.byteorder}u{layout.stored.itemsize}")
        rows = values.view(bits).reshape(-1, layout.width)
        native = bits.newbyteorder("=")
        summed = np.cumsum(rows, axis=1, dtype=native)
        values = summed.reshape(-1).view(layout.stored.newbyteorder("="))
    out[first : first + count] = values
    return True
