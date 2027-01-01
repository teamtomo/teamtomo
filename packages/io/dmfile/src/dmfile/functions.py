"""Read DM files."""

from __future__ import annotations

import mmap
from typing import TYPE_CHECKING

import numpy as np

from ._arrays import read_array
from .header import DMHeader, find_images
from .tags import TagReader

if TYPE_CHECKING:
    import os

    from numpy.typing import DTypeLike


def read(
    path: str | os.PathLike[str],
    *,
    image: int | None = None,
    dtype: DTypeLike | None = None,
    threads: int | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Read an image, such as a gain reference, from a DM3 or DM4 file.

    Parameters
    ----------
    path
        The file.
    image
        Which of `DMHeader.images` to read. By default, the first that is not a
        thumbnail.
    dtype
        The type of the array returned, by default that of the file. Asking for
        float32 here is faster than converting the array afterwards.
    threads
        At most this many threads read; by default, one per CPU up to 16.
    out
        An array to read into, rather than a new one: reading many images of one
        shape into the same array is faster. It has the shape of the data, is
        C-contiguous, and has the type `dtype` if that is given, or else one that
        can hold all values of the file's. If reading fails, it may hold part of
        the data.

    Returns
    -------
    numpy.ndarray
        The image, with the shape `DMImage.shape`: `out`, if given. Its first row is
        at the top in DigitalMicrograph.
    """
    header = read_header(path)
    try:
        chosen = header.image if image is None else header.images[image]
        stored = chosen.dtype.newbyteorder(chosen.data.byte_order)
        if out is not None:
            _check_out(out, chosen.shape, chosen.dtype, dtype)
            dtype = out.dtype
        with open(path, "rb") as file:
            array = read_array(
                file.fileno(),
                chosen.data.offset,
                stored,
                chosen.shape,
                None if dtype is None else np.dtype(dtype),
                threads,
                out,
            )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if chosen.is_colour:
        # a pixel is one integer, 0xAARRGGBB
        little_endian = chosen.data.byte_order == "<"
        array = array[..., [2, 1, 0, 3] if little_endian else [1, 2, 3, 0]]
        if out is not None:
            out[...] = array
            return out
    return array


def _check_out(
    out: np.ndarray,
    shape: tuple[int, ...],
    stored: np.dtype,
    dtype: DTypeLike | None,
) -> None:
    """Refuse an array that the data can't be read into."""
    if out.shape != shape:
        raise ValueError(f"out has shape {out.shape}, and the data {shape}")
    if not (out.flags.c_contiguous and out.flags["W"] and out.dtype.isnative):
        raise ValueError(
            "out must be C-contiguous, writable and in this machine's byte order"
        )
    if dtype is not None:
        if out.dtype != np.dtype(dtype):
            raise ValueError(f"out is {out.dtype}, and dtype {np.dtype(dtype)}")
    elif not np.can_cast(stored, out.dtype, "safe"):
        raise ValueError(
            f"out is {out.dtype}, which can't hold all {stored} values: pass "
            f"dtype={out.dtype.name!r} to convert them anyway"
        )


def read_header(path: str | os.PathLike[str]) -> DMHeader:
    """Read all but the images of a DM3 or DM4 file.

    Parameters
    ----------
    path
        The file.

    Returns
    -------
    DMHeader
        The shapes, types and pixel sizes of the images, and all tags.
    """
    with open(path, "rb") as file:
        if not file.read(1):
            raise ValueError(f"{path}: not a DM3 or DM4 file: it is empty")
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            reader = TagReader(data)
            try:
                tags = reader.read()
                return DMHeader(reader.version, find_images(tags), tags)
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
