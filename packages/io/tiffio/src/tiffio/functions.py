"""Read and write TIFF files."""

from __future__ import annotations

import contextlib
import mmap
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._strips import default_threads, read_pages
from ._write import write_images
from .header import (
    DEFLATE,
    DTYPES,
    LZW,
    NONE,
    Layout,
    TIFFHeader,
    read_layout,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import ArrayLike, DTypeLike

WRITTEN = [np.dtype(name) for name in DTYPES.values()]


def read(
    path: str | os.PathLike[str],
    *,
    frames: int | slice | None = None,
    dtype: DTypeLike | None = None,
    threads: int | None = None,
    out: np.ndarray | None = None,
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
    out
        An array to read into, rather than a new one: reading many movies of one
        shape into the same array is faster. It has the shape of the data, is
        C-contiguous, and has the type `dtype` if that is given, or else one that
        can hold all values of the file's. If reading fails, it may hold part of
        the data.

    Returns
    -------
    numpy.ndarray
        The data, with the shape `TIFFHeader.shape`: `out`, if given. The first row
        is the first in the file, whatever `TIFFHeader.orientation` is.
    """
    threads = _checked(threads)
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
        is_one = not isinstance(frames, slice) and stop - start == 1
        if out is not None:
            image = (layout.height, layout.width)
            shape = image if is_one else (stop - start, *image)
            _check_out(out, shape, native, dtype)
            dtype = out.dtype
        wanted = native if dtype is None else np.dtype(dtype)
        # the kernels convert to float32 only
        read_as = wanted if wanted in (native, np.float32) else native
        into = out if read_as == wanted else None
        images = read_pages(fd, layout, start, stop, read_as, threads, into)
    if out is not None:
        if into is None:
            np.copyto(out, images[0] if is_one else images, casting="unsafe")
        return out
    images = images.astype(wanted, copy=False)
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


def write(
    path: str | os.PathLike[str],
    data: ArrayLike,
    *,
    pixel_size: float | Sequence[float] | None = None,
    compression: Literal["lzw", "deflate"] | None = "lzw",
    description: str = "",
    overwrite: bool = False,
    threads: int | None = None,
) -> None:
    """Write an image, or the frames of a movie, to a TIFF file.

    The file appears, or replaces the one there was, once it is complete. It is a
    BigTIFF file if it has to be: from 4 GB on.

    Parameters
    ----------
    path
        The file.
    data
        An image ``(y, x)`` or images ``(n, y, x)``, of integers of 8, 16 or 32 bits
        or floating point numbers of 16, 32 or 64. bool is written as uint8.
    pixel_size
        The size of a pixel in Angstroms: one number, or two for y and x.
    compression
        ``"lzw"``, which suits frames of counted electrons; ``"deflate"``, which
        suits floating point numbers and images of many values; or None. None of
        them loses anything.
    description
        Text to keep with the first image.
    overwrite
        Whether to replace a file that exists.
    threads
        At most this many threads pack the data; by default, one per CPU up to 16.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists: pass overwrite=True to replace it")
    methods = {None: NONE, "lzw": LZW, "deflate": DEFLATE}
    if compression not in methods:
        raise ValueError(f"compression is 'lzw', 'deflate' or None: not {compression}")
    threads = _checked(threads)
    images = np.asarray(data)
    if images.ndim not in (2, 3) or images.size == 0:
        raise ValueError(f"a TIFF file can't hold an array of shape {images.shape}")
    if images.dtype == bool:
        images = images.astype(np.uint8)
    if images.dtype.newbyteorder("=") not in WRITTEN:
        raise TypeError(
            f"{images.dtype.name} is not written: convert the array to one of "
            f"{', '.join(dtype.name for dtype in WRITTEN)}"
        )
    images = np.ascontiguousarray(images, images.dtype.newbyteorder("<"))
    images = images.reshape(-1, *images.shape[-2:])
    sizes = None if pixel_size is None else _two(pixel_size)

    target = Path(os.path.realpath(path))
    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    try:
        with open(partial, "wb") as file:
            method = methods[compression]
            write_images(file, images, method, sizes, description, threads)
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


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


def _two(pixel_size: float | Sequence[float]) -> tuple[float, float]:
    sizes = np.broadcast_to(np.asarray(pixel_size, np.float64), 2)
    if not (np.isfinite(sizes).all() and (sizes > 0).all()):
        raise ValueError(f"a pixel can't have the size {pixel_size}")
    return float(sizes[0]), float(sizes[1])


def _checked(threads: int | None) -> int:
    if threads is not None and threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
    return threads or default_threads()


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
