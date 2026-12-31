"""The Mojo STAR tokeniser: kernel loading, threads, and loop blocks to columns.

``star_cpu`` (``_mojo/star_cpu.mojo``) is compiled, cached and loaded on its
first use by ``teamtomo_mojo_utils.KernelLoader``. When it can't be had -- the
``mojo`` package is not installed (Windows, Intel macOS), the build fails, the
process was forked after loading -- the error is kept, and `starfile.read`
parses with pandas instead; a ``MojoFallbackWarning`` says why and how to fix
it, once per process (``TEAMTOMO_MOJO_QUIET=1`` silences it,
``TEAMTOMO_MOJO_STRICT=1`` makes it an error).

Each kernel call processes a range of chunks with the GIL released, so the
chunks of a pass are spread over a pool of Python threads.
"""

from __future__ import annotations

import os
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from teamtomo_mojo_utils import KernelLoader

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_MOJO_DIR = pathlib.Path(__file__).resolve().parent / "_mojo"
KERNELS = KernelLoader(_MOJO_DIR, {"cpu": "star_cpu"}, package="starfile")

#: Bytes, and rows, per chunk of work: big enough that a call's overhead
#: (microseconds) is negligible, small enough to balance threads.
_BYTES_PER_CHUNK = 1 << 20
_ROWS_PER_CHUNK = 16384
# NOT_INT, NOT_FLOAT, HAS_NA, HAS_EMPTY in _mojo/starfile/tokens.mojo
_NOT_INT, _NOT_FLOAT, _HAS_NA, _HAS_EMPTY = 1, 2, 4, 8
# its LONG_INT, INFINITE, COMMENT_IN_TOKEN, QUOTE_IN_TOKEN: a block for pandas
_UNUSUAL = 16 | 32 | 64 | 128
_INT64, _FLOAT64, _STRING = 0, 1, 2
_NA_TOKENS = pa.array(["nan", "NaN", "<NA>"])
# pandas reads these as booleans: leave such columns to it
_BOOL_TOKENS = pa.array(["True", "TRUE", "true", "False", "FALSE", "false"])


def default_threads() -> int:
    """The CPUs this process may run on."""
    if hasattr(os, "process_cpu_count"):  # Python >= 3.13
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def kernels() -> ModuleType | None:
    """The loaded ``star_cpu`` module, or None after warning why it isn't."""
    error = KERNELS.load_error("cpu")
    if error is None:
        return KERNELS.kernels("cpu")
    KERNELS.report_fallback("cpu", error, instead="its pandas parser")
    return None


_pool: ThreadPoolExecutor | None = None
_pool_owner = (0, 0)  # (pid, workers) the pool was made for
_pool_lock = threading.Lock()


def _executor(threads: int) -> ThreadPoolExecutor:
    global _pool, _pool_owner
    with _pool_lock:
        if _pool is None or _pool_owner != (os.getpid(), threads):
            _pool = ThreadPoolExecutor(threads, thread_name_prefix="starfile")
            _pool_owner = (os.getpid(), threads)
        return _pool


def _run(
    kernel: Callable[[tuple[int, ...]], object],
    args: tuple[int, ...],
    n_chunks: int,
    threads: int,
) -> list[object]:
    """Run ``kernel(args + (k, k + 1))`` for every chunk ``k``, on ``threads``."""
    if threads == 1 or n_chunks == 1:
        return [kernel((*args, 0, n_chunks))]
    pool = _executor(threads)
    return list(pool.map(lambda k: kernel((*args, k, k + 1)), range(n_chunks)))


def _lines(
    star: ModuleType, kind: str, base: int, s: int, e: int, threads: int
) -> np.ndarray:
    """Starts of the rows, or ``data_`` lines, of ``[s, e)`` (int64)."""
    n_chunks = max(1, min(64 * threads, (e - s) // _BYTES_PER_CHUNK))
    counts = np.zeros(n_chunks, np.int64)
    out = np.empty(0, np.int64)
    args: tuple[int, ...] = (base, s, e, n_chunks, counts.ctypes.data, out.ctypes.data)
    _run(getattr(star, f"count_{kind}"), args, n_chunks, threads)
    firsts = np.concatenate([[0], np.cumsum(counts)])
    out = np.empty(int(firsts[-1]), np.int64)
    counts[:] = firsts[:-1]
    args = (base, s, e, n_chunks, counts.ctypes.data, out.ctypes.data)
    _run(getattr(star, f"fill_{kind}"), args, n_chunks, threads)
    return out


def data_lines(star: ModuleType, raw: bytes, threads: int) -> np.ndarray:
    """Positions of the lines of ``raw`` that start with ``data_`` (after blanks)."""
    base = np.frombuffer(raw, np.uint8).ctypes.data
    return _lines(star, "data_lines", base, 0, len(raw), threads)


def read_loop(
    star: ModuleType,
    raw: bytes,
    s: int,
    e: int,
    columns: Sequence[str],
    parse_as_string: Sequence[str],
    threads: int,
) -> pd.DataFrame | None:
    """The loop block whose rows are ``raw[s:e]``, as `starfile.read` gives it.

    Columns are int64 if every value is an integer, else float64 if every
    value is a number or missing (``nan``, ``NaN``, ``<NA>``, ``""``), else
    strings; the column names in `parse_as_string` stay strings. Returns
    None for what this tokeniser leaves to pandas: rows without one value per
    column, comment or quote characters inside a value, very long integers,
    ``inf`` and booleans.
    """
    if e - s >= 1 << 32:
        return None
    base = np.frombuffer(raw, np.uint8).ctypes.data
    ncol = len(columns)
    rows = _lines(star, "rows", base, s, e, threads)
    n_rows = len(rows)
    if n_rows == 0:
        return pd.DataFrame(np.zeros(shape=(0, ncol)), columns=list(columns))

    n_chunks = max(1, min(64 * threads, n_rows // _ROWS_PER_CHUNK))
    starts = np.empty((ncol, n_rows), np.uint32)
    lens = np.empty((ncol, n_rows), np.uint32)
    chunk_flags = np.empty((n_chunks, ncol), np.uint8)
    args: tuple[int, ...] = (base, s, rows.ctypes.data, n_rows, ncol)
    args += (starts.ctypes.data, lens.ctypes.data, chunk_flags.ctypes.data, n_chunks)
    if any(_run(star.tokenise, args, n_chunks, threads)):
        return None
    flags = np.bitwise_or.reduce(chunk_flags, axis=0)
    if np.any(flags & _UNUSUAL):
        return None

    kinds = np.full(ncol, _STRING, np.uint8)
    values: list[np.ndarray | pd.Series | None] = [None] * ncol
    for c, name in enumerate(columns):
        if name in parse_as_string:
            continue
        if not flags[c] & (_NOT_INT | _HAS_NA):
            kinds[c], values[c] = _INT64, np.empty(n_rows, np.int64)
        elif not flags[c] & _NOT_FLOAT:
            kinds[c], values[c] = _FLOAT64, np.empty(n_rows, np.float64)
    outs = np.array([0 if v is None else v.ctypes.data for v in values], np.int64)
    args = (base, s, starts.ctypes.data, lens.ctypes.data, n_rows, ncol)
    args += (kinds.ctypes.data, outs.ctypes.data, n_chunks)
    _run(star.parse_numeric, args, n_chunks, threads)

    for c in range(ncol):
        # what `pd.to_numeric` would leave as text: only quoted "" and NAs
        if kinds[c] == _FLOAT64 and flags[c] & _HAS_EMPTY:
            if np.isnan(values[c]).all():  # type: ignore[arg-type]
                kinds[c] = _STRING
        if kinds[c] == _STRING:
            values[c] = _strings(star, base, s, starts[c], lens[c], threads)
            if values[c] is None:
                return None
    df = pd.DataFrame(dict(enumerate(values)), copy=False)
    df.columns = list(columns)
    return df


def _strings(
    star: ModuleType,
    base: int,
    s: int,
    starts: np.ndarray,
    lens: np.ndarray,
    threads: int,
) -> pd.Series | None:
    """One column of strings, with the NA tokens missing, as pandas reads text.

    None if it holds a boolean, which pandas would read as one.
    """
    n_rows = len(starts)
    offsets = np.empty(n_rows + 1, np.int64)
    offsets[0] = 0
    np.cumsum(lens, out=offsets[1:])
    data = np.empty(int(offsets[-1]), np.uint8)
    n_chunks = max(1, min(64 * threads, n_rows // _ROWS_PER_CHUNK))
    args: tuple[int, ...] = (base, s, starts.ctypes.data, lens.ctypes.data, n_rows)
    args += (offsets.ctypes.data, data.ctypes.data, n_chunks)
    _run(star.copy_strings, args, n_chunks, threads)
    buffers = [None, pa.py_buffer(offsets), pa.py_buffer(data)]
    array = pa.Array.from_buffers(pa.large_string(), n_rows, buffers)
    if pc.any(pc.is_in(array, value_set=_BOOL_TOKENS)).as_py():
        return None
    is_na = pc.is_in(array, value_set=_NA_TOKENS)
    if pc.any(is_na).as_py():
        array = pc.if_else(is_na, pa.scalar(None, pa.large_string()), array)
    if offsets[-1] < 1 << 31:
        array = array.cast(pa.string())
    dtype = pd.Series(["text"]).dtype  # how pandas reads text: str, or object
    if isinstance(dtype, pd.StringDtype):
        return pd.Series(pd.arrays.ArrowStringArray(array)).astype(dtype)
    text = pd.Series(array.to_numpy(zero_copy_only=False), dtype=object)
    return text.where(text.notna(), np.nan)
