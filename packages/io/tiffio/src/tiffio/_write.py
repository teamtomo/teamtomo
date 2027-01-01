"""Writing TIFF files, whose strips are packed on several threads."""

from __future__ import annotations

import struct
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

from ._mojo_backend import pack_kernel
from .header import LZW, NONE

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Bytes of an image in a strip: enough to pack well, and few enough that the
#: strips of one image keep several threads busy when it is read.
_STRIP = 1 << 18
#: Bytes of an image that one thread packs at a time.
_CHUNK = 1 << 20
#: The bytes that a file can have without being a BigTIFF file.
_LARGEST_CLASSIC = (1 << 32) - 1
_DATA_START = 16  # after the header, of either kind
_SHORT, _LONG, _RATIONAL, _LONG8 = 3, 4, 5, 16


def write_images(
    file: Any,
    images: np.ndarray,
    compression: int,
    pixel_size: tuple[float, float] | None,
    description: str,
    threads: int,
) -> None:
    """Write images [n, y, x], contiguous and little-endian, to an open file."""
    n_images, height, width = images.shape
    row_bytes = width * images.itemsize
    rows = min(height, max(1, _STRIP // row_bytes))
    n_strips = -(-height // rows)
    file.write(b"\0" * _DATA_START)
    sizes = np.empty((n_images, n_strips), np.int64)
    at_once = max(1, _CHUNK // (rows * row_bytes))
    starts = [(n, k) for n in range(n_images) for k in range(0, n_strips, at_once)]

    def pack(start: tuple[int, int]) -> memoryview:
        n, k = start
        part = images[n, k * rows : (k + at_once) * rows]
        raw = part.reshape(-1).view(np.uint8)
        return _pack(raw, rows * row_bytes, compression, sizes[n, k : k + at_once])

    for packed in _in_order(pack, starts, threads if compression != NONE else 1):
        file.write(packed)

    ends = _DATA_START + np.cumsum(sizes.reshape(-1))
    offsets = np.concatenate([[_DATA_START], ends[:-1]]).reshape(sizes.shape)
    tags = {
        256: (_LONG, [width]),
        257: (_LONG, [height]),
        258: (_SHORT, [8 * images.itemsize]),
        259: (_SHORT, [compression]),
        262: (_SHORT, [1]),  # 0 is black
        277: (_SHORT, [1]),  # one value per pixel
        278: (_LONG, [rows]),
        339: (_SHORT, [{"u": 1, "i": 2, "f": 3}[images.dtype.kind]]),
    }
    if pixel_size is not None:
        for tag, size in zip((283, 282), pixel_size, strict=True):  # of y and x
            tags[tag] = (_RATIONAL, _ratio(1e8 / size))  # pixels in a centimetre
        tags[296] = (_SHORT, [3])
    _write_pages(file, int(ends[-1]), tags, description, offsets, sizes)


def _pack(
    raw: np.ndarray, strip_bytes: int, compression: int, sizes: np.ndarray
) -> memoryview:
    """Pack strips, and set the size of each."""
    if compression == NONE:
        sizes[:] = strip_bytes
        sizes[-1] = raw.size - (len(sizes) - 1) * strip_bytes
        return memoryview(raw)
    kernel = pack_kernel()
    if kernel is not None:
        # `most_packed` of each strip, in `_mojo/tiffio/strings.mojo`
        out = np.empty(2 * raw.size + 512 * len(sizes), np.uint8)
        found = np.empty(len(sizes), np.int64)
        addresses = (out.ctypes.data, found.ctypes.data)
        args = (raw.ctypes.data, raw.size, strip_bytes, *addresses, compression)
        n = kernel(args)
        sizes[:] = found
        return memoryview(out[:n])
    strips = [raw[i : i + strip_bytes] for i in range(0, raw.size, strip_bytes)]
    if compression == LZW:
        import imagecodecs  # slow to import, and only needed without Mojo

        packed = [bytes(imagecodecs.lzw_encode(strip.tobytes())) for strip in strips]
    else:
        packed = [zlib.compress(strip, 1) for strip in strips]
    sizes[:] = [len(strip) for strip in packed]
    return memoryview(b"".join(packed))


def _in_order(
    pack: Any, starts: list[tuple[int, int]], threads: int
) -> Iterator[memoryview]:
    """What `pack` makes of each start, a few of them ahead of what is used."""
    if threads == 1 or len(starts) == 1:
        yield from map(pack, starts)
        return
    with ThreadPoolExecutor(min(threads, len(starts))) as pool:
        waiting = deque(pool.submit(pack, start) for start in starts[: 2 * threads])
        try:
            for start in starts[2 * threads :]:
                yield waiting.popleft().result()
                waiting.append(pool.submit(pack, start))
            while waiting:
                yield waiting.popleft().result()
        finally:
            for future in waiting:
                future.cancel()


def _ratio(value: float) -> list[int]:
    """A positive number as a fraction of 32-bit integers."""
    largest = (1 << 32) - 1
    limit = max(1, min(largest, int(largest / value)))
    fraction = Fraction(value).limit_denominator(limit)
    if not 0 < fraction.numerator <= largest:
        raise ValueError("a TIFF file can't hold this pixel size")
    return [fraction.numerator, fraction.denominator]


def _write_pages(
    file: Any,
    at: int,
    tags: dict[int, tuple[int, list[int]]],
    description: str,
    offsets: np.ndarray,
    sizes: np.ndarray,
) -> None:
    """Write the directories of all pages from byte `at`, then the header."""
    text = description.encode() + b"\0" if description else b""
    # more than the tables of all pages take
    tables = len(offsets) * (1024 + 16 * offsets.shape[1]) + len(text)
    big = at + tables > _LARGEST_CLASSIC
    offset_type = _LONG8 if big else _LONG
    header_at = at + at % 2
    file.write(b"\0" * (header_at - at))
    at = header_at
    for n in range(len(offsets)):
        entries: dict[int, tuple[int, int, bytes]] = {
            tag: (type_, len(values) // (2 if type_ == _RATIONAL else 1),
                  _numbers(type_, values))
            for tag, (type_, values) in tags.items()
        }  # fmt: skip
        n_strips = offsets.shape[1]
        entries[273] = (offset_type, n_strips, _numbers(offset_type, offsets[n]))
        entries[279] = (_LONG, n_strips, _numbers(_LONG, sizes[n]))
        if n == 0 and text:
            entries[270] = (2, len(text), text)
        page = _page(entries, at, big, is_last=n == len(offsets) - 1)
        file.write(page)
        at += len(page)
    file.seek(0)
    if big:
        file.write(struct.pack("<2sHHHQ", b"II", 43, 8, 0, header_at))
    else:
        file.write(struct.pack("<2sHI", b"II", 42, header_at))


def _numbers(type_: int, values: Any) -> bytes:
    dtype = {_SHORT: "<u2", _LONG: "<u4", _RATIONAL: "<u4", _LONG8: "<u8"}[type_]
    return np.asarray(values).astype(dtype).tobytes()


def _page(
    entries: dict[int, tuple[int, int, bytes]], at: int, big: bool, is_last: bool
) -> bytes:
    """The directory of a page at byte `at`, and the values that it points to.

    The next page, if there is one, is right after it.
    """
    count, entry, offset = ("<Q", "<HHQ", "<Q") if big else ("<H", "<HHI", "<I")
    wide = 8 if big else 4
    values_at = at + struct.calcsize(count)
    values_at += len(entries) * (struct.calcsize(entry) + wide) + wide
    directory = struct.pack(count, len(entries))
    values = b""
    for tag, (type_, n, raw) in sorted(entries.items()):
        directory += struct.pack(entry, tag, type_, n)
        if len(raw) <= wide:
            directory += raw.ljust(wide, b"\0")
        else:
            directory += struct.pack(offset, values_at + len(values))
            values += raw + b"\0" * (len(raw) % 2)
    values += b"\0" * (-(values_at + len(values)) % 8)
    next_page = 0 if is_last else values_at + len(values)
    return directory + struct.pack(offset, next_page) + values
