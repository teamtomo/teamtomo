"""Arrays stored in files, read by several threads at once.

A file in the page cache, or on a fast or distant disk, is read several times
faster by many threads than by one, and so is the memory of a new array first
written to. Values that need no change are read straight into the array. Others
are converted by the Mojo kernels, or by numpy where those can't be had, a small
piece at a time, so that they pass through memory once.

This file is the same in the packages ``mrcio`` and ``dmfile``.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from ._mojo_backend import read_kernel

if TYPE_CHECKING:
    from collections.abc import Callable

#: Bytes that one thread reads at a time.
_CHUNK = 4 << 20
#: Bytes that numpy converts at a time.
_BUFFER = 1 << 20
_MAX_THREADS = 16
_KERNEL_DTYPES = {"int8", "uint8", "int16", "uint16", "float16", "float32"}


def default_threads() -> int:
    """The CPUs this process may run on, or 16 if there are more."""
    if hasattr(os, "sched_getaffinity"):
        return min(_MAX_THREADS, len(os.sched_getaffinity(0)))
    return min(_MAX_THREADS, os.cpu_count() or 1)


def run_chunks(
    work: Callable[[int, int], object], size: int, chunk: int, threads: int
) -> list[object]:
    """``work(start, stop)`` for every chunk of ``range(size)``, in order."""
    starts = range(0, size, chunk)
    if threads == 1 or len(starts) <= 1:
        return [work(i, min(i + chunk, size)) for i in starts]
    with ThreadPoolExecutor(min(threads, len(starts))) as pool:
        return list(pool.map(lambda i: work(i, min(i + chunk, size)), starts))


def read_into(fd: int, offset: int, out: np.ndarray) -> None:
    """Fill a contiguous array with the bytes from `offset` of a file."""
    view = memoryview(out.reshape(-1).view(np.uint8))
    done = 0
    while done < len(view):
        if hasattr(os, "preadv"):
            n = os.preadv(fd, [view[done:]], offset + done)
        else:  # Windows: `read_array` uses one thread there
            os.lseek(fd, offset + done, os.SEEK_SET)
            data = os.read(fd, min(len(view) - done, _CHUNK))
            n = len(data)
            view[done : done + n] = data
        if n == 0:
            raise ValueError("the file ends before its data does")
        done += n


def read_array(
    fd: int,
    offset: int,
    stored: np.dtype,
    shape: tuple[int, ...],
    dtype: np.dtype | None = None,
    threads: int | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Read an array of `shape` that starts at byte `offset` of a file.

    Parameters
    ----------
    fd
        A file descriptor open for reading.
    offset
        The byte that the array starts at.
    stored
        The type of the values in the file, with their byte order.
    shape
        The shape of the array.
    dtype
        The type of the array returned: by default `stored`, in the byte order
        of this machine.
    threads
        At most this many threads read; by default, one per CPU up to 16.
    out
        A contiguous array of this shape and type to read into, rather than a new
        one, whose memory takes time to set up.

    Returns
    -------
    numpy.ndarray
        `out`, or a new array, contiguous, that can be written to.
    """
    if threads is not None and threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
    threads = threads or default_threads()
    if not hasattr(os, "preadv"):
        threads = 1
    native = stored.newbyteorder("=")
    dtype = native if dtype is None else np.dtype(dtype)
    if out is None:
        out = np.empty(shape, dtype)
    flat = out.reshape(-1)
    size = stored.itemsize

    if stored == dtype:

        def read(start: int, stop: int) -> None:
            read_into(fd, offset + start * size, flat[start:stop])

        run_chunks(read, flat.size, _CHUNK // size, threads)
        return out

    # the kernels convert real values, of which a complex one is two
    source, target, values = stored, dtype, flat
    if stored.kind == "c" and dtype.kind == "c":
        source = np.dtype(f"{stored.byteorder}f{size // 2}")
        target = np.dtype(f"f{dtype.itemsize // 2}")
        values = flat.view(target)
    kernel = None
    # a small array isn't worth the time that loading the kernels takes
    if source.name in _KERNEL_DTYPES and values.size * source.itemsize > _CHUNK:
        if target == np.float32 or target == source.newbyteorder("="):
            kernel = read_kernel()
    if kernel is not None:
        width = source.itemsize
        as_float = target == np.float32 and source.name != "float32"
        address = values.ctypes.data

        def convert(start: int, stop: int) -> None:
            complete = kernel(
                (
                    source.name,
                    as_float,
                    fd,
                    offset + start * width,
                    stop - start,
                    not source.isnative,
                    address + start * target.itemsize,
                )
            )
            if not complete:
                raise ValueError("the file ends before its data does")

        run_chunks(convert, values.size, _CHUNK // width, threads)
        return out

    def convert_with_numpy(start: int, stop: int) -> None:
        buffer = np.empty(min(stop - start, max(1, _BUFFER // size)), stored)
        for i in range(start, stop, len(buffer)):
            piece = buffer[: min(len(buffer), stop - i)]
            read_into(fd, offset + i * size, piece)
            flat[i : i + len(piece)] = piece

    run_chunks(convert_with_numpy, flat.size, _CHUNK // size, threads)
    return out
