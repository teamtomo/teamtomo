"""Read and write MRC files."""

from __future__ import annotations

import bz2
import contextlib
import dataclasses
import gzip
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._arrays import read_array, run_chunks
from ._write import statistics, write_array
from .header import HEADER_SIZE, MRCHeader, build_header, parse_header

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import ArrayLike, DTypeLike

_COMPLEX_INT16, _PACKED = 3, 101
_WRITTEN_AS = {
    "bool": "int8",
    "int8": "int8",
    "uint8": "uint16",
    "int16": "int16",
    "uint16": "uint16",
    "float16": "float16",
    "float32": "float32",
    "float64": "float32",
    "complex64": "complex64",
    "complex128": "complex64",
}
_WRITTEN_MODES = {
    "int8": 0,
    "int16": 1,
    "float32": 2,
    "complex64": 4,
    "uint16": 6,
    "float16": 12,
}


def read(
    path: str | os.PathLike[str],
    *,
    sections: int | slice | None = None,
    dtype: DTypeLike | None = None,
    threads: int | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Read the data of an MRC file.

    Parameters
    ----------
    path
        The file, which may be compressed with gzip or bzip2.
    sections
        Read only these images of a stack, or sections of a volume: an index, for
        one without the first axis, or a slice of consecutive ones. By default,
        all.
    dtype
        The type of the array returned. By default, that of the file: int8 (uint8
        if IMOD wrote unsigned bytes), int16, uint16, float16, float32 or
        complex64, or uint8 for 4-bit data. Asking for float32 here is faster
        than converting the array afterwards.
    threads
        At most this many threads read; by default, one per CPU up to 16.
    out
        An array to read into, rather than a new one: reading many files of one
        shape into the same array is faster. It has the shape of the data, is
        C-contiguous, and has the type `dtype` if that is given, or else one that
        can hold all values of the file's. If reading fails, it may hold part of
        the data.

    Returns
    -------
    numpy.ndarray
        The data, with the shape `MRCHeader.shape`: `out`, if given.
    """
    with _open(path) as (file, compressed):
        header = _read_header(file, path)
        shape, first = _select(header.shape, sections)
        try:
            if out is not None:
                _check_out(out, shape, header.dtype, dtype)
                dtype = out.dtype
            return _read_data(
                file, compressed, header, shape, first, dtype, threads, out
            )
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error


def read_header(path: str | os.PathLike[str]) -> MRCHeader:
    """Read the header of an MRC file.

    Parameters
    ----------
    path
        The file, which may be compressed with gzip or bzip2.

    Returns
    -------
    MRCHeader
        The shape and type of the data, the pixel size, and the rest.
    """
    with _open(path) as (file, _):
        return _read_header(file, path)


def memmap(
    path: str | os.PathLike[str], mode: Literal["r", "r+", "c"] = "r"
) -> np.memmap:
    """Map the data of an MRC file into memory, to read only what is used.

    Parameters
    ----------
    path
        The file. It can't be compressed, or of a mode that numpy has no type for
        (complex int16 and 4-bit).
    mode
        ``"r"`` for a read-only array, ``"r+"`` to change the file by changing
        the array (its header's statistics stay as they are), or ``"c"`` to
        change the array only.

    Returns
    -------
    numpy.memmap
        The data, in the byte order of the file.
    """
    with _open(path) as (file, compressed):
        header = _read_header(file, path)
    if compressed:
        raise ValueError(f"{path} is compressed: it can't be mapped, only read")
    if header.mode in (_COMPLEX_INT16, _PACKED):
        raise ValueError(
            f"{path} has mode {header.mode}: it can't be mapped, only read"
        )
    dtype = header.dtype.newbyteorder(header.byte_order)
    return np.memmap(
        path, dtype=dtype, mode=mode, offset=header.data_offset, shape=header.shape
    )


def write(
    path: str | os.PathLike[str],
    data: ArrayLike,
    *,
    pixel_size: float | Sequence[float] | None = None,
    origin: Sequence[float] | None = None,
    image_stack: bool = False,
    labels: Sequence[str] = ("Written by mrcio",),
    extended_header: bytes = b"",
    exttype: str = "",
    overwrite: bool = False,
) -> None:
    """Write an array to an MRC file.

    The file appears, or replaces the one there was, once it is complete.

    Parameters
    ----------
    path
        The file. It is compressed if its name ends in ``.gz`` or ``.bz2``.
    data
        An image, a volume or a stack of images, or a stack of volumes (4D).
        float64 is written as float32, complex128 as complex64, uint8 as uint16
        and bool as int8; other integers that MRC files can't hold are refused.
    pixel_size
        The size of a voxel in Angstroms: one number, or one per axis (zyx, or
        yx).
    origin
        The position of the first voxel in Angstroms (zyx, or yx).
    image_stack
        Whether a 3D array is a stack of images, rather than a volume.
    labels
        At most 10 lines of at most 80 characters.
    extended_header
        Bytes to put between the header and the data.
    exttype
        What the extended header holds, in at most 4 characters.
    overwrite
        Whether to replace a file that exists.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists: pass overwrite=True to replace it")
    array = _storable(np.asarray(data))

    def header(values: tuple[float, float, float, float]) -> bytes:
        with np.errstate(over="ignore"):
            low, high, mean, rms = (float(np.float32(value)) for value in values)
        fixed = build_header(
            array.shape,
            _WRITTEN_MODES[array.dtype.name],
            image_stack=image_stack,
            pixel_size=_three(pixel_size, "pixel_size"),
            origin=_three(origin, "origin"),
            statistics=(low, high, mean, rms),
            labels=tuple(labels),
            exttype=exttype,
            extended_size=len(extended_header),
        )
        return fixed + extended_header

    offset = len(header((0.0, 0.0, 0.0, 0.0)))  # and check the arguments
    with _replacing(path) as partial:
        if path.suffix in (".gz", ".bz2"):
            open_compressed: Any = gzip.open if path.suffix == ".gz" else bz2.open
            with open_compressed(partial, "wb") as file:
                file.write(header(statistics(array)))
                file.write(memoryview(array.reshape(-1).view(np.uint8)))
        else:
            with open(partial, "wb") as file:
                values = write_array(file.fileno(), offset, array)
                file.seek(0)
                file.write(header(values))


def _storable(array: np.ndarray) -> np.ndarray:
    """The array as MRC files store it: little-endian and contiguous."""
    if array.ndim not in (2, 3, 4) or array.size == 0:
        raise ValueError(f"an MRC file can't hold an array of shape {array.shape}")
    name = array.dtype.name
    if name not in _WRITTEN_AS:
        raise TypeError(
            f"an MRC file can't hold {name}: convert the array to one of "
            f"{', '.join(sorted(_WRITTEN_MODES))}"
        )
    return np.ascontiguousarray(array, np.dtype(_WRITTEN_AS[name]).newbyteorder("<"))


def _three(
    values: float | Sequence[float] | None, name: str
) -> tuple[float, float, float]:
    if values is None:
        return (0.0, 0.0, 0.0)
    if isinstance(values, Sequence) or np.ndim(values) == 1:
        sizes = [float(value) for value in values]  # type: ignore[union-attr]
        if len(sizes) == 2:
            sizes = [sizes[-1] if name == "pixel_size" else 0.0, *sizes]
        if len(sizes) != 3:
            raise ValueError(f"{name} has 2 or 3 values, not {len(sizes)}")
        return (sizes[0], sizes[1], sizes[2])
    size = float(values)
    return (size, size, size)


@contextlib.contextmanager
def _replacing(path: Path) -> Iterator[Path]:
    """A file to write, that takes the place of `path` if nothing goes wrong."""
    target = Path(os.path.realpath(path))
    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    try:
        yield partial
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def _open(path: str | os.PathLike[str]) -> Iterator[tuple[Any, bool]]:
    """A file, or what a compressed one holds, and whether it is compressed."""
    with open(path, "rb") as file:
        start = file.read(3)
        # an MRC file starts with its width, which these would make at least 5 M
        if start[:2] == b"\x1f\x8b":
            opener: Any = gzip.open
        elif start == b"BZh":
            opener = bz2.open
        else:
            yield file, False
            return
    with opener(path, "rb") as file:
        yield file, True


def _read_header(file: Any, path: str | os.PathLike[str]) -> MRCHeader:
    file.seek(0)
    try:
        header, extended_size = parse_header(file.read(HEADER_SIZE))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    extended = file.read(extended_size)
    if len(extended) < extended_size:
        raise ValueError(f"{path}: the file ends within its extended header")
    return dataclasses.replace(header, extended_header=extended)


def _select(
    shape: tuple[int, ...], sections: int | slice | None
) -> tuple[tuple[int, ...], int]:
    """The shape of some sections, and which is the first."""
    if sections is None:
        return shape, 0
    if len(shape) == 2:
        raise ValueError("the file holds one image: it has no sections to choose")
    if not isinstance(sections, slice):
        index = range(shape[0])[sections]
        return shape[1:], index
    start, stop, step = sections.indices(shape[0])
    if step != 1:
        raise ValueError(f"sections must be consecutive, not {sections}")
    return (max(0, stop - start), *shape[1:]), start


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


def _read_data(
    file: Any,
    compressed: bool,
    header: MRCHeader,
    shape: tuple[int, ...],
    first: int,
    dtype: DTypeLike | None,
    threads: int | None,
    out: np.ndarray | None,
) -> np.ndarray:
    # the type and shape of the file's own values
    stored, stored_shape = header.dtype.newbyteorder(header.byte_order), shape
    if header.mode == _COMPLEX_INT16:
        stored, stored_shape = np.dtype(f"{header.byte_order}i2"), (*shape, 2)
    elif header.mode == _PACKED:
        stored_shape = (*shape[:-1], (shape[-1] + 1) // 2)
    # the first axis of the file's data is there in `shape`, or was indexed away
    one = stored_shape[1:] if len(shape) == len(header.shape) else stored_shape
    offset = header.data_offset + first * int(np.prod(one)) * stored.itemsize
    wanted = None if dtype is None else np.dtype(dtype)

    def values(as_type: np.dtype | None, into: np.ndarray | None = None) -> np.ndarray:
        if not compressed:
            return read_array(
                file.fileno(), offset, stored, stored_shape, as_type, threads, into
            )
        size = int(np.prod(stored_shape)) * stored.itemsize
        file.seek(offset)
        raw = file.read(size)
        if len(raw) < size:
            raise ValueError("the file ends before its data does")
        array = np.frombuffer(raw, stored).reshape(stored_shape)
        if into is not None:
            np.copyto(into, array, casting="unsafe")
            return into
        return array.astype(as_type or stored.newbyteorder("="))

    if header.mode == _COMPLEX_INT16:
        array = values(np.dtype("float32")).view(np.complex64)[..., 0]
    elif header.mode == _PACKED:
        array = _unpack(values(None), shape, threads)
    else:
        return values(wanted, out)
    if out is not None:
        np.copyto(out, array, casting="unsafe")
        return out
    return array if wanted is None else array.astype(wanted, copy=False)


def _unpack(
    packed: np.ndarray, shape: tuple[int, ...], threads: int | None
) -> np.ndarray:
    """4-bit values, two in a byte with the first in its low bits, row by row."""
    out = np.empty(shape, np.uint8)
    rows, packed_rows = out.reshape(-1, shape[-1]), packed.reshape(-1, packed.shape[-1])

    def unpack(start: int, stop: int) -> None:
        some = packed_rows[start:stop]
        np.bitwise_and(some, 15, out=rows[start:stop, 0::2])
        np.right_shift(some[:, : shape[-1] // 2], 4, out=rows[start:stop, 1::2])

    run_chunks(unpack, len(rows), 256, threads or 8)
    return out
