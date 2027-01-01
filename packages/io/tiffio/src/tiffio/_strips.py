"""Reading strips of images on several threads."""

from __future__ import annotations

import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from ._mojo_backend import kernels, read_kernel
from .header import LZW, NONE

if TYPE_CHECKING:
    from collections.abc import Callable

    from .header import Layout

#: The most bytes of an image, unpacked, that one thread reads at a time, if its
#: strips aren't larger. Of less data it is down to a quarter, to keep all busy.
_CHUNK = 4 << 20
#: Bytes of a strip, packed, from which several threads may unpack it.
_LARGE_STRIP = 1 << 20
#: Bytes that the decoders may read past a strip.
_PADDING = 16
#: Bytes of a large strip that one thread converts at a time.
_BLOCK = 1 << 20
_FIRST_PIECE = 9  # the same as in `_mojo/tiffio/lzw.mojo`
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
        rows = min(max(1, _CHUNK // 4 // row_bytes), layout.height)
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
    fd: int,
    layout: Layout,
    start: int,
    stop: int,
    dtype: np.dtype,
    threads: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Read pages `start` to `stop` as `dtype`: [page, y, x], into `out` if given."""
    if out is None:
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
            return _read_strips(kernel, fd, layout, table, first, last, out)

        if (
            layout.compression == LZW
            and len(table) < threads
            and table[:, 1].max() >= _LARGE_STRIP
        ):
            damaged = _read_large_strips(kernel, fd, layout, table, out, threads)
            _check(damaged, table, layout, start)
            return out

    else:

        def read(first: int, last: int) -> int:
            for i in range(first, last):
                if not _read_strip(fd, layout, table[i], out.reshape(-1)):
                    return i
            return -1

    strip_bytes = int(table[:, 3].max()) * stored.itemsize
    total = int(table[:, 3].sum()) * stored.itemsize
    chunk = min(_CHUNK, max(_CHUNK // 4, total // (8 * threads)))
    at_once = max(1, chunk // strip_bytes)
    firsts = range(0, len(table), at_once)
    if threads == 1 or len(firsts) == 1:
        results = [read(0, len(table))]
    else:
        with ThreadPoolExecutor(min(threads, len(firsts))) as pool:
            ranges = [(i, min(i + at_once, len(table))) for i in firsts]
            results = list(pool.map(lambda both: read(*both), ranges))
    for damaged in results:
        _check(damaged, table, layout, start)
    return out


def _check(damaged: int, table: np.ndarray, layout: Layout, start: int) -> None:
    """Raise an error if a strip is damaged, and not -1."""
    if damaged >= 0:
        page = start + int(table[damaged, 2]) // (layout.height * layout.width)
        raise ValueError(f"image {page} is damaged, or cut short")


def _read_strips(
    kernel: Callable[..., int],
    fd: int,
    layout: Layout,
    table: np.ndarray,
    first: int,
    last: int,
    out: np.ndarray,
    *,
    memory: int = 0,
    compression: int | None = None,
) -> int:
    """Read strips with the kernel: -1, or the first that is damaged.

    They are in the file, or at the address `memory`, where they may be unpacked
    already: then `compression` is NONE.
    """
    stored = layout.stored.newbyteorder("=")
    args = (stored.name, out.dtype != stored, fd, table.ctypes.data, first, last)
    packing = layout.compression if compression is None else compression
    swap = not layout.stored.isnative
    values = (layout.differences, swap, layout.width, out.ctypes.data, memory)
    return int(kernel((*args, packing, *values)))


def _read_large_strips(
    kernel: Callable[..., int],
    fd: int,
    layout: Layout,
    table: np.ndarray,
    out: np.ndarray,
    threads: int,
) -> int:
    """Read strips of LZW one by one: -1, or the first that is damaged.

    Several threads unpack each, if it has pieces that can be unpacked on their own.
    """
    size = layout.stored.itemsize
    is_direct = (
        out.dtype == layout.stored and out.dtype.isnative and not layout.differences
    )
    flat = out.reshape(-1)
    with ThreadPoolExecutor(threads) as pool:
        for i, (offset, n_packed, first, count) in enumerate(table.tolist()):
            packed = np.empty(n_packed + _PADDING, np.uint8)
            if not _read_bytes(fd, offset, packed[:n_packed], pool):
                return i
            values = flat[first : first + count]
            if is_direct:
                unpacked = values.view(np.uint8)
            else:
                unpacked = np.empty(count * size + _PADDING, np.uint8)
            if not _unpack_pieces(packed, unpacked[: count * size], pool, threads):
                whole = np.array([[0, n_packed, 0, count]], np.int64)
                memory = packed.ctypes.data
                if (
                    _read_strips(kernel, fd, layout, whole, 0, 1, values, memory=memory)
                    != -1
                ):
                    return i
            elif not is_direct:
                at_once = max(1, _BLOCK // (layout.width * size)) * layout.width
                firsts = np.arange(0, count, at_once)
                blocks = np.empty((len(firsts), 4), np.int64)
                blocks[:, 0] = firsts * size
                blocks[:, 2] = firsts
                blocks[:, 3] = np.minimum(at_once, count - firsts)
                blocks[:, 1] = blocks[:, 3] * size

                def finish(
                    k: int,
                    blocks: np.ndarray = blocks,
                    values: np.ndarray = values,
                    memory: int = unpacked.ctypes.data,
                ) -> None:
                    _read_strips(
                        kernel, fd, layout, blocks, k, k + 1, values,
                        memory=memory, compression=NONE,
                    )  # fmt: skip

                list(pool.map(finish, range(len(blocks))))
    return -1


def _read_bytes(
    fd: int, offset: int, into: np.ndarray, pool: ThreadPoolExecutor
) -> bool:
    """Fill an array with the bytes from `offset`; False if they aren't there."""
    view = memoryview(into)

    def read(start: int) -> bool:
        stop = min(start + _CHUNK, len(view))
        while start < stop:
            n = os.preadv(fd, [view[start:stop]], offset + start)
            if n == 0:
                return False
            start += n
        return True

    return all(pool.map(read, range(0, len(view), _CHUNK)))


def _unpack_pieces(
    packed: np.ndarray, into: np.ndarray, pool: ThreadPoolExecutor, threads: int
) -> bool:
    """Unpack a strip of LZW, `_PADDING` bytes longer than it is, on several threads.

    False if it has to be unpacked from its start: it is damaged, or doesn't have
    pieces of equal size.
    """
    module = kernels()
    if module is None:
        return False
    strip = (packed.ctypes.data, packed.size - _PADDING)
    bits = module.lzw_piece_bits(strip)
    if bits == 0:
        return False
    n = -(-(strip[1] * 8 - _FIRST_PIECE) // bits)
    places = np.zeros(n + 1, np.int64)  # of each piece, and the end of the last
    at_once = -(-n // (4 * threads))
    ranges = [(i, min(i + at_once, n)) for i in range(0, n, at_once)]

    def measure(both: tuple[int, int]) -> bool:
        args = (*strip, bits, *both, places.ctypes.data + places.itemsize)
        return bool(module.lzw_measure(args))

    def unpack(both: tuple[int, int]) -> bool:
        args = (*strip, bits, *both, places.ctypes.data, into.ctypes.data)
        return bool(module.lzw_unpack(args))

    if not all(pool.map(measure, ranges)):
        return False
    np.cumsum(places, out=places)
    return bool(places[-1] == into.size) and all(pool.map(unpack, ranges))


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
