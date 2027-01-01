"""The structure of a TIFF file: its pages, and where their strips are.

A TIFF file is a chain of pages, each described by a directory of tags: numbers or
text, by the number of the tag. BigTIFF files differ in the width of offsets and
counts, 8 bytes and not 4 (or 2).
"""

from __future__ import annotations

import dataclasses
import struct
from typing import Any, Literal

import numpy as np

NONE, LZW, DEFLATE, OLD_DEFLATE = 1, 5, 8, 32946
COMPRESSIONS = {NONE: "none", LZW: "lzw", DEFLATE: "deflate", OLD_DEFLATE: "deflate"}

_REDUCED, _WIDTH, _HEIGHT, _BITS, _COMPRESSION = 254, 256, 257, 258, 259
_FILL_ORDER, _DESCRIPTION, _OFFSETS, _ORIENTATION = 266, 270, 273, 274
_SAMPLES, _ROWS, _BYTE_COUNTS = 277, 278, 279
_X_RESOLUTION, _Y_RESOLUTION, _RESOLUTION_UNIT = 282, 283, 296
_PREDICTOR, _TILE_WIDTH, _FORMAT = 317, 322, 339

#: numpy's names of the types of tags. Rationals are two integers.
_TYPES = {1: "u1", 2: "S1", 3: "u2", 4: "u4", 5: "2u4", 6: "i1", 7: "u1", 8: "i2",
          9: "i4", 10: "2i4", 11: "f4", 12: "f8", 13: "u4", 16: "u8", 17: "i8",
          18: "u8"}  # fmt: skip
_DTYPES = {(1, 8): "uint8", (1, 16): "uint16", (1, 32): "uint32",
           (2, 8): "int8", (2, 16): "int16", (2, 32): "int32",
           (3, 16): "float16", (3, 32): "float32", (3, 64): "float64"}  # fmt: skip
#: Angstroms in the units of a resolution: an inch and a centimetre.
_UNITS = {2: 2.54e8, 3: 1e8}
#: Angstroms. Larger pixels are of a screen or a printer, not of a specimen.
_LARGEST_PIXEL = 1e5
#: More than a byte of LZW or deflate can stand for.
_MOST_UNPACKED = 4096


@dataclasses.dataclass(frozen=True)
class TIFFHeader:
    """What a TIFF file says about its images.

    Attributes
    ----------
    shape
        The shape of the data: ``(y, x)`` for a single image, and ``(n, y, x)``
        for the frames of a movie.
    dtype
        The type that the data is stored as.
    compression
        ``"none"``, ``"lzw"`` or ``"deflate"``.
    pixel_size
        The size of a pixel in Angstroms along y and x, or None if the file
        doesn't say.
    orientation
        The TIFF orientation: 1 if the first row is at the top and the first
        column on the left, as for a file that doesn't say; 4 if the first row is
        at the bottom; up to 8. It is not applied to the data.
    description
        The text that came with the first image.
    """

    shape: tuple[int, ...]
    dtype: np.dtype
    compression: str
    pixel_size: tuple[float, float] | None
    orientation: int
    description: str = dataclasses.field(repr=False)


@dataclasses.dataclass(frozen=True)
class Layout:
    """How the pages of a file are stored, which are all alike."""

    header: TIFFHeader
    n_pages: int
    height: int
    width: int
    stored: np.dtype  # with the byte order
    compression: int
    differences: bool  # whether rows hold differences between neighbours
    rows_per_strip: int
    offsets: np.ndarray  # [page, strip], int64
    byte_counts: np.ndarray


class _Tags:
    """The tags of one page, found in the bytes of a file."""

    def __init__(self, data: Any, order: Literal["<", ">"], big: bool, at: int) -> None:
        self._data = data
        self._order: Literal["<", ">"] = order
        count_format, entry_format, size = (
            ("Q", "HHQ8s", 20) if big else ("H", "HHI4s", 12)
        )
        (count,) = _unpack(data, order + count_format, at)
        at += struct.calcsize(order + count_format)
        if count * size > len(data) - at:
            raise ValueError("damaged: a page has more tags than the file holds")
        self._entries = {}
        for i in range(count):
            tag, type_, n, value = _unpack(data, order + entry_format, at + i * size)
            self._entries[tag] = (type_, n, value)
        self._offset_format = order + ("Q" if big else "I")
        (self.next_page,) = _unpack(data, self._offset_format, at + count * size)

    def __contains__(self, tag: int) -> bool:
        return tag in self._entries

    def array(self, tag: int) -> np.ndarray:
        """All values of a tag."""
        type_, n, value = self._entries[tag]
        if type_ not in _TYPES:
            raise ValueError(f"damaged: tag {tag} has the unknown type {type_}")
        dtype = np.dtype(_TYPES[type_]).newbyteorder(self._order)
        if dtype.subdtype is not None:
            dtype = np.dtype((dtype.base.newbyteorder(self._order), dtype.shape))
        size = n * dtype.itemsize
        raw = value
        if size > len(value):
            (at,) = struct.unpack(self._offset_format, value)
            if size > len(self._data) or at > len(self._data) - size:
                raise ValueError("the file ends before its tags do")
            raw = self._data[at : at + size]
        return np.frombuffer(raw[:size], dtype)

    def integer(self, tag: int, default: int | None = None) -> int:
        """The first value of a tag."""
        if tag not in self._entries:
            if default is None:
                raise ValueError(f"damaged: a page lacks tag {tag}")
            return default
        values = self.array(tag)
        if values.size == 0 or values.dtype.kind not in "iu":
            raise ValueError(f"damaged: tag {tag} is not a number")
        return int(values.reshape(-1)[0])

    def text(self, tag: int) -> str:
        if tag not in self._entries:
            return ""
        return self.array(tag).tobytes().split(b"\0")[0].decode("utf-8", "replace")

    def ratio(self, tag: int) -> float:
        """A tag that is a fraction, or 0."""
        if tag not in self._entries:
            return 0.0
        values = self.array(tag)
        if values.ndim != 2 or len(values) == 0 or values[0, 1] == 0:
            return 0.0
        return float(values[0, 0]) / float(values[0, 1])


def _unpack(data: Any, format_: str, at: int) -> tuple[Any, ...]:
    try:
        return struct.unpack_from(format_, data, at)
    except struct.error as error:
        raise ValueError("the file ends before its tags do") from error


def read_layout(data: Any) -> Layout:
    """The layout of a file, from its bytes."""
    mark = bytes(data[:4])
    orders: dict[bytes, Literal["<", ">"]] = {b"II": "<", b"MM": ">"}
    order = orders.get(mark[:2])
    version = int.from_bytes(mark[2:], "little" if order == "<" else "big")
    if order is None or version not in (42, 43):
        raise ValueError("not a TIFF file")
    big = version == 43
    (at,) = _unpack(data, order + ("Q" if big else "I"), 8 if big else 4)
    pages: list[_Tags] = []
    seen = set()
    while at != 0:
        if at in seen:
            raise ValueError("damaged: its pages don't end")
        seen.add(at)
        page = _Tags(data, order, big, at)
        at = page.next_page
        if not page.integer(_REDUCED, 0) & 1:  # a small picture of another page
            pages.append(page)
    if not pages:
        raise ValueError("the file holds no image")

    first = pages[0]
    form = _form(first)
    for i, page in enumerate(pages):
        if _form(page) != form:
            raise ValueError(f"its images are not all alike: image {i} differs")
    height, width, stored_name, compression, predictor, rows = form
    description = first.text(_DESCRIPTION)
    _check_all_have_pages(description, len(pages))
    stored = np.dtype(stored_name).newbyteorder(order)
    offsets, byte_counts = _strips(pages, form, stored, len(data))
    shape = (height, width) if len(pages) == 1 else (len(pages), height, width)
    header = TIFFHeader(
        shape=shape,
        dtype=np.dtype(stored_name),
        compression=COMPRESSIONS[compression],
        pixel_size=_pixel_size(first),
        orientation=first.integer(_ORIENTATION, 1),
        description=description,
    )
    return Layout(
        header=header,
        n_pages=len(pages),
        height=height,
        width=width,
        stored=stored,
        compression=compression,
        differences=predictor == 2,
        rows_per_strip=rows,
        offsets=offsets,
        byte_counts=byte_counts,
    )


def _form(page: _Tags) -> tuple[int, int, str, int, int, int]:
    """Height, width, dtype, compression, predictor and rows per strip."""
    if _TILE_WIDTH in page:
        raise ValueError("images stored as tiles can't be read, only as strips")
    if page.integer(_SAMPLES, 1) != 1:
        raise ValueError("images with several values per pixel can't be read")
    if page.integer(_FILL_ORDER, 1) != 1:
        raise ValueError("images with the bits of each byte reversed can't be read")
    height, width = page.integer(_HEIGHT), page.integer(_WIDTH)
    if height < 1 or width < 1:
        raise ValueError(f"damaged: an image has the shape {(height, width)}")
    kind = (page.integer(_FORMAT, 1), page.integer(_BITS, 1))
    if kind not in _DTYPES:
        names = {1: "unsigned integers", 2: "integers", 3: "floating point numbers"}
        what = names.get(kind[0], f"values of format {kind[0]}")
        raise ValueError(f"{what} of {kind[1]} bits can't be read")
    compression = page.integer(_COMPRESSION, 1)
    if compression not in COMPRESSIONS:
        raise ValueError(
            f"images compressed by method {compression} can't be read: only LZW, "
            "deflate, and those that are not compressed"
        )
    predictor = 1 if compression == NONE else page.integer(_PREDICTOR, 1)
    if predictor not in (1, 2):
        raise ValueError(f"images with predictor {predictor} can't be read")
    rows = min(page.integer(_ROWS, height), height)
    if rows < 1:
        raise ValueError("damaged: its strips have no rows")
    return height, width, _DTYPES[kind], compression, predictor, rows


def _check_all_have_pages(description: str, n_pages: int) -> None:
    """Refuse the files whose later images only their own programs can find."""
    n_images = 1
    if description.startswith("ImageJ="):
        for line in description.splitlines():
            key, _, value = line.partition("=")
            if key == "images" and value.isdigit():
                n_images = int(value)
    if n_images > n_pages or '"truncated": true' in description:
        raise ValueError("only the first of its images are described as TIFF does")


def _strips(
    pages: list[_Tags],
    form: tuple[int, int, str, int, int, int],
    stored: np.dtype,
    file_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Where the strips of each page are, and their bytes."""
    height, width, _, compression, _, rows = form
    row_bytes = width * stored.itemsize
    n_strips = -(-height // rows)
    sizes = np.full(n_strips, rows * row_bytes, dtype=np.int64)
    sizes[-1] = (height - (n_strips - 1) * rows) * row_bytes
    if n_strips > file_size:
        raise ValueError("the file ends before its data does")
    offsets = np.empty((len(pages), n_strips), np.int64)
    counts = np.empty_like(offsets)
    for i, page in enumerate(pages):
        if _OFFSETS not in page:
            raise ValueError(f"damaged: image {i} has no strips")
        found = page.array(_OFFSETS)
        n_bytes = sizes
        # some writers leave the sizes out, or wrong, where they can be told
        if compression != NONE:
            if _BYTE_COUNTS not in page:
                raise ValueError(f"damaged: image {i} does not say how long it is")
            n_bytes = page.array(_BYTE_COUNTS)
        if len(found) < n_strips or len(n_bytes) < n_strips:
            raise ValueError(f"damaged: image {i} lacks some of its strips")
        offsets[i], counts[i] = found[:n_strips], n_bytes[:n_strips]
    if offsets.min() < 0 or counts.min() < 0:
        raise ValueError("damaged: a strip has no place")
    if np.any(offsets > file_size - counts):
        raise ValueError("the file ends before its data does")
    if np.any(sizes > counts * _MOST_UNPACKED):
        raise ValueError("damaged: a strip is too short for its image")
    return offsets, counts


def _pixel_size(page: _Tags) -> tuple[float, float] | None:
    unit = _UNITS.get(page.integer(_RESOLUTION_UNIT, 2))
    resolutions = (page.ratio(_Y_RESOLUTION), page.ratio(_X_RESOLUTION))
    if unit is None or min(resolutions) <= 0:
        return None
    y, x = (unit / resolution for resolution in resolutions)
    return (y, x) if max(y, x) < _LARGEST_PIXEL else None
