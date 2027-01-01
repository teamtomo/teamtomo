"""Writing the values of an array to a file, and finding their statistics."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import numpy as np

from ._arrays import default_threads, run_chunks
from ._mojo_backend import write_kernel

if TYPE_CHECKING:
    from collections.abc import Sequence

_CHUNK = 4 << 20
_BUFFER = 1 << 17  # values that numpy goes through at a time
#: One thread writes to a file at a time: a second has its statistics done
#: meanwhile, and more only wait.
_WRITERS = 2

Statistics = tuple[float, float, float, float]
Partial = tuple[float, float, complex, float]


def write_array(fd: int, offset: int, array: np.ndarray) -> Statistics:
    """Write a contiguous array at byte `offset`: its min, max, mean and rms."""
    values = array.reshape(-1)
    size = values.itemsize
    centre = _centre(values)
    kernel = None
    # a small array isn't worth the time that loading the kernels takes
    if values.nbytes > _CHUNK and values.dtype.kind != "c":
        kernel = write_kernel()
    address = values.ctypes.data

    def write(start: int, stop: int) -> Partial:
        at = offset + start * size
        if kernel is not None:
            args = (values.dtype.name, fd, at, stop - start)
            done, *partial = kernel((*args, address + start * size, centre))
            if done:
                low, high, total, squares = partial
                return low, high, total, squares
            # numpy's way fails as well, with the reason
        _write_bytes(fd, at, values[start:stop])
        return _partial_statistics(values[start:stop], centre)

    threads = min(_WRITERS, default_threads()) if hasattr(os, "pwrite") else 1
    partials: Any = run_chunks(write, values.size, _CHUNK // size, threads)
    return _combine(partials, values, centre)


def statistics(array: np.ndarray) -> Statistics:
    """The minimum, maximum, mean and rms deviation of an array."""
    values = array.reshape(-1)
    centre = _centre(values)
    partials: Any = run_chunks(
        lambda start, stop: _partial_statistics(values[start:stop], centre),
        values.size,
        _CHUNK // values.itemsize,
        default_threads(),
    )
    return _combine(partials, values, centre)


def _centre(values: np.ndarray) -> float:
    """A value near the mean, from which differences are summed."""
    if values.dtype.kind == "c":
        return 0.0
    first = float(np.mean(values[: 1 << 14], dtype=np.float64))
    return first if math.isfinite(first) else 0.0


def _write_bytes(fd: int, offset: int, values: np.ndarray) -> None:
    view = memoryview(values.view(np.uint8))
    done = 0
    while done < len(view):
        if hasattr(os, "pwrite"):
            done += os.pwrite(fd, view[done:], offset + done)
        else:  # Windows
            os.lseek(fd, offset + done, os.SEEK_SET)
            done += os.write(fd, view[done : done + _CHUNK])


def _partial_statistics(values: np.ndarray, centre: float) -> Partial:
    """The minimum, maximum, and sums of the differences from `centre`."""
    lows, highs = [], []
    total: complex = 0.0
    squares = 0.0
    ordered = values.dtype.kind != "c"
    wide = np.float64 if ordered else np.complex128
    with np.errstate(invalid="ignore", over="ignore"):
        for i in range(0, values.size, _BUFFER):
            piece = values[i : i + _BUFFER]
            if piece.dtype == np.float16:
                piece = piece.astype(np.float32)
            if ordered:
                lows.append(piece.min())
                highs.append(piece.max())
            differences = piece.astype(wide) - centre
            total += differences.sum().item()
            # not a dot product: BLAS would start a pool of threads for each
            parts = differences.view(np.float64)
            squares += float(np.square(parts, out=parts).sum())
        if not ordered:
            return 0.0, -1.0, total, squares
        return float(np.min(lows)), float(np.max(highs)), total, squares


def _combine(
    partials: Sequence[Partial], values: np.ndarray, centre: float
) -> Statistics:
    lows, highs, sums, squares = zip(*partials, strict=True)
    difference = sum(sums) / values.size
    variance = sum(squares) / values.size - abs(difference) ** 2
    # rounding can leave a constant array a variance just below 0
    rms = math.nan if math.isnan(variance) else math.sqrt(max(variance, 0.0))
    if values.dtype.kind == "c":
        # complex values have no order: the format marks what is not set by a
        # maximum below the minimum, and a mean below both
        return 0.0, -1.0, -2.0, rms
    mean = centre + difference.real
    return float(np.min(lows)), float(np.max(highs)), mean, rms
