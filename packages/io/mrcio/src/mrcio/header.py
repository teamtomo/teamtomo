"""The header of an MRC file."""

from __future__ import annotations

import dataclasses
import struct
from typing import Literal

import numpy as np

HEADER_SIZE = 1024
#: The type of the values of each mode. Mode 3, complex int16, and mode 101, two
#: 4-bit values per byte, have no numpy type: they are read as these.
MODES = {
    0: "int8",
    1: "int16",
    2: "float32",
    3: "complex64",
    4: "complex64",
    6: "uint16",
    12: "float16",
    101: "uint8",
}
_IMAGE_STACK = 0
_VOLUME = 1
_VOLUME_STACK = 401
_IMOD_STAMP = 1146047817
_LABEL_SIZE = 80

# nx ny nz mode | nstart xyz | mx my mz | cell xyz, angles | mapc mapr maps |
# dmin dmax dmean | ispg nsymbt | extra | exttype version | extra | origin xyz |
# MAP machst | rms nlabl | labels
_FIELDS = "4i 3i 3i 6f 3i 3f 2i 8s 4s i 84s 3f 4s 4s f i 800s"
_IMOD_FIELDS = "2i"  # stamp and flags, in the second `extra`
_IMOD_OFFSET = 152


@dataclasses.dataclass(frozen=True)
class MRCHeader:
    """What an MRC file says about its data.

    Lengths are in Angstroms, and values per axis are in the order of the axes of
    the data: for a volume z, y, x.

    Attributes
    ----------
    shape
        The shape of the data: ``(y, x)`` for a single image, ``(n, y, x)`` for a
        stack of images, ``(z, y, x)`` for a volume and ``(n, z, y, x)`` for a
        stack of volumes.
    dtype
        The type that the data is read as.
    mode
        The MRC mode: how the values are stored.
    pixel_size
        The size of a voxel along the last three axes (of a pixel, along the last
        two), 0 where the file doesn't say.
    origin
        The position of the first voxel along the same axes.
    start
        The index of the first voxel along the same axes, in the unit cell's grid.
    space_group
        0 for a stack of images, 1 for a volume, 401 for a stack of volumes.
    minimum, maximum, mean, rms
        The statistics that the header holds, which may not be set: then the
        maximum is less than the minimum, the mean less than both, or the rms
        negative.
    labels
        The text labels.
    exttype
        What the extended header holds, e.g. ``"FEI1"`` or ``"SERI"``.
    extended_header
        The bytes of the extended header.
    byte_order
        ``"<"`` (little-endian) or ``">"``.
    """

    shape: tuple[int, ...]
    dtype: np.dtype
    mode: int
    pixel_size: tuple[float, ...]
    origin: tuple[float, ...]
    start: tuple[int, ...]
    space_group: int
    minimum: float
    maximum: float
    mean: float
    rms: float
    labels: tuple[str, ...]
    exttype: str
    extended_header: bytes = dataclasses.field(repr=False)
    byte_order: Literal["<", ">"] = "<"

    @property
    def data_offset(self) -> int:
        """The byte of the file that the data starts at."""
        return HEADER_SIZE + len(self.extended_header)


def _byte_order(raw: bytes) -> Literal["<", ">"]:
    """The byte order in which the header makes sense.

    The machine stamp says it, but some programs write a wrong one: it only
    decides when the mode, and which axes are the columns, are possible in both.
    """
    possible: list[Literal["<", ">"]] = []
    orders: tuple[Literal["<", ">"], ...] = ("<", ">")
    for order in orders:
        (mode,) = struct.unpack_from(f"{order}i", raw, 12)
        (columns,) = struct.unpack_from(f"{order}i", raw, 64)
        if mode in MODES and 0 <= columns <= 3:
            possible.append(order)
    if not possible:
        (mode,) = struct.unpack_from("<i", raw, 12)
        raise ValueError(f"not an MRC file, or one of an unknown mode ({mode})")
    if len(possible) == 1:
        return possible[0]
    return ">" if raw[212] == 0x11 else "<"


def parse_header(raw: bytes) -> tuple[MRCHeader, int]:
    """The header in the first 1024 bytes of a file, without its extended header.

    Returns the size of the extended header too.
    """
    if len(raw) < HEADER_SIZE:
        raise ValueError("not an MRC file: it is shorter than an MRC header")
    order = _byte_order(raw)
    fields = struct.unpack_from(order + _FIELDS, raw)
    nx, ny, nz, mode = fields[:4]
    starts = fields[4:7]
    intervals, cell = fields[7:10], fields[10:13]
    axes = fields[16:19]
    minimum, maximum, mean, space_group, extended_size = fields[19:24]
    exttype = fields[25]
    origin = fields[28:31]
    rms, n_labels, labels = fields[33:36]
    if min(nx, ny, nz) < 1 or extended_size < 0:
        raise ValueError(f"not an MRC file: it has the shape {(nz, ny, nx)}")

    shape: tuple[int, ...] = (nz, ny, nx)
    if 401 <= space_group <= 630:
        if intervals[2] < 1 or nz % intervals[2]:
            raise ValueError(
                f"{nz} sections are not a stack of volumes of {intervals[2]} sections"
            )
        shape = (nz // intervals[2], intervals[2], ny, nx)
    elif space_group == _IMAGE_STACK and nz == 1:
        shape = (ny, nx)

    # which of x, y and z the columns, rows and sections are
    if sorted(axes) != [1, 2, 3]:
        axes = (1, 2, 3)
    order_zyx = [axis - 1 for axis in reversed(axes)]
    n_axes = min(3, len(shape))
    sizes = [c / m if m > 0 else 0.0 for c, m in zip(cell, intervals, strict=True)]

    dtype = np.dtype(MODES[mode])
    if mode == 0:
        # IMOD's older files, and some others that carry its stamp, hold unsigned
        # bytes, and say so
        stamp, flags = struct.unpack_from(order + _IMOD_FIELDS, raw, _IMOD_OFFSET)
        if stamp == _IMOD_STAMP and not flags & 1:
            dtype = np.dtype("uint8")
    texts = [
        labels[i * _LABEL_SIZE : (i + 1) * _LABEL_SIZE]
        for i in range(min(max(n_labels, 0), 10))
    ]
    header = MRCHeader(
        shape=shape,
        dtype=dtype,
        mode=mode,
        pixel_size=tuple(sizes[a] for a in order_zyx)[-n_axes:],
        origin=tuple(origin[a] for a in order_zyx)[-n_axes:],
        start=tuple(reversed(starts))[-n_axes:],
        space_group=space_group,
        minimum=minimum,
        maximum=maximum,
        mean=mean,
        rms=rms,
        labels=tuple(_text(label) for label in texts),
        exttype=_text(exttype),
        extended_header=b"",
        byte_order=order,
    )
    return header, extended_size


def _text(raw: bytes) -> str:
    return raw.split(b"\0")[0].decode("latin-1").rstrip()


def build_header(
    shape: tuple[int, ...],
    mode: int,
    *,
    image_stack: bool,
    pixel_size: tuple[float, float, float],
    origin: tuple[float, float, float],
    statistics: tuple[float, float, float, float],
    labels: tuple[str, ...],
    exttype: str,
    extended_size: int,
) -> bytes:
    """The 1024 bytes of a little-endian header (`pixel_size`, `origin`: zyx)."""
    ny, nx = shape[-2:]
    nz = int(np.prod(shape[:-2], dtype=np.int64))
    mz = shape[-3] if len(shape) >= 3 else 1
    space_group = _VOLUME
    if len(shape) == 4:
        space_group = _VOLUME_STACK
    elif len(shape) == 2 or image_stack:
        space_group, mz = _IMAGE_STACK, 1
    grid = (nx, ny, mz)
    cell = [n * size for n, size in zip(grid, reversed(pixel_size), strict=True)]
    texts = [label.encode("latin-1", "replace") for label in labels]
    if len(texts) > 10 or any(len(text) > _LABEL_SIZE for text in texts):
        raise ValueError("an MRC file has at most 10 labels of at most 80 characters")
    if len(exttype) > 4:
        raise ValueError(f"exttype has at most 4 characters: {exttype!r}")
    return struct.pack(
        "<" + _FIELDS,
        *(nx, ny, nz, mode),
        *(0, 0, 0),
        *grid,
        *(*cell, 90.0, 90.0, 90.0),
        *(1, 2, 3),
        *statistics[:3],
        *(space_group, extended_size),
        b"",
        *(exttype.encode("latin-1"), 20141),
        b"",
        *reversed(origin),
        *(b"MAP ", b"\x44\x44\0\0"),
        *(statistics[3], len(texts)),
        b"".join(text.ljust(_LABEL_SIZE) for text in texts),
    )
