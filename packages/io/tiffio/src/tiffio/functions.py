"""Read TIFF files."""

from __future__ import annotations

import contextlib
import mmap
import os
from typing import TYPE_CHECKING

import numpy as np

from ._strips import default_threads, read_pages
from .header import Layout, TIFFHeader, read_layout

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import DTypeLike


def read(
    path: str | os.PathLike[str],
    *,
    frames: int | slice | None = None,
    dtype: DTypeLike | None = None,
    threads: int | None = None,
) -> np.ndarray:
    """Read a movie, an image or a gain reference from a TIFF file.

    Parameters
    ----------
    path
        The file.
    frames
        Read only these frames of a movie: an index, for one without the first
        axis, or a slice of consecutive ones. By default, all.
    dtype
        The type of the array returned, by default that of the file. Asking for
        float32 here is faster than converting the array afterwards.
    threads
        At most this many threads read; by default, one per CPU up to 16.

    Returns
    -------
    numpy.ndarray
        The data, with the shape `TIFFHeader.shape`. The first row is the first in
        the file, whatever `TIFFHeader.orientation` is.
    """
    if threads is not None and threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
    threads = threads or default_threads()
    if not hasattr(os, "pread"):
        threads = 1
    with _open(path) as (fd, layout):
        start, stop = 0, layout.n_pages
        if isinstance(frames, slice):
            start, stop, step = frames.indices(layout.n_pages)
            if step != 1:
                raise ValueError(f"frames must be consecutive, not {frames}")
            stop = max(start, stop)
        elif frames is not None:
            start = range(layout.n_pages)[frames]
            stop = start + 1
        native = layout.header.dtype
        wanted = native if dtype is None else np.dtype(dtype)
        # the kernels convert to float32 only
        read_as = wanted if wanted in (native, np.float32) else native
        images = read_pages(fd, layout, start, stop, read_as, threads)
    images = images.astype(wanted, copy=False)
    is_one = isinstance(frames, slice) is False and stop - start == 1
    return images[0] if is_one else images


def read_header(path: str | os.PathLike[str]) -> TIFFHeader:
    """Read the shape, type and pixel size of the images in a TIFF file.

    Parameters
    ----------
    path
        The file.

    Returns
    -------
    TIFFHeader
        What the file says about its images.
    """
    with _open(path) as (_, layout):
        return layout.header


@contextlib.contextmanager
def _open(path: str | os.PathLike[str]) -> Iterator[tuple[int, Layout]]:
    """A file's descriptor and layout. Errors on the way name the file."""
    with open(path, "rb") as file:
        try:
            if not file.read(1):
                raise ValueError("not a TIFF file: it is empty")
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                layout = read_layout(data)
            yield file.fileno(), layout
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
