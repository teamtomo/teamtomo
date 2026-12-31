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

    Returns
    -------
    numpy.ndarray
        The image, with the shape `DMImage.shape`. Its first row is at the top in
        DigitalMicrograph.
    """
    header = read_header(path)
    try:
        chosen = header.image if image is None else header.images[image]
        stored = chosen.dtype.newbyteorder(chosen.data.byte_order)
        with open(path, "rb") as file:
            array = read_array(
                file.fileno(),
                chosen.data.offset,
                stored,
                chosen.shape,
                None if dtype is None else np.dtype(dtype),
                threads,
            )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if chosen.is_colour:
        # a pixel is one integer, 0xAARRGGBB
        little_endian = chosen.data.byte_order == "<"
        array = array[..., [2, 1, 0, 3] if little_endian else [1, 2, 3, 0]]
    return array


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
