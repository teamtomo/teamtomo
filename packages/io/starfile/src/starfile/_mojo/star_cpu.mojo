"""Tokenise and parse STAR files (Python module `star_cpu`).

Compiled on first use (see `starfile/_mojo_backend.py`). Every entry point
takes one tuple `a` of integers -- raw addresses of contiguous buffers, sizes,
and a range `[k0, k1)` of work chunks -- and processes those chunks with the
GIL released, so that Python threads can run several calls at once (the
module needs only `mojo`, not `max`). The work is done by the Mojo package
`starfile`, a link to `packages/mojo/starfile`. A chunk is a range of bytes (`count_rows`, `fill_rows`, `count_data_lines`,
`fill_data_lines`) or of rows (`tokenise`, `parse_numeric`, `copy_strings`).

`base` is the file: its bytes are followed by a NUL byte (CPython guarantees
one after the data of a `bytes` object), which ends the last line if the file
does not. Positions in `base` are int64; the field starts of a loop block are
uint32, relative to its start `s` (so a block is less than 4 GiB).
"""

from std.math import ceildiv
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

import starfile.tokens as tokens
from starfile.tokens import BytePtr, I64Ptr, U32Ptr


def _lines[
    data_lines: Bool, fill: Bool
](a: PythonObject) raises -> PythonObject:
    """`tokens.find_lines`: a = (base, s, e, n_chunks, counts, out, k0, k1)."""
    var base = BytePtr(unsafe_from_address=Int(py=a[0]))
    var s = Int(py=a[1])
    var e = Int(py=a[2])
    var n_chunks = Int(py=a[3])
    var counts = I64Ptr(unsafe_from_address=Int(py=a[4]))
    var out_ptr = I64Ptr(unsafe_from_address=Int(py=a[5]))
    var k0 = Int(py=a[6])
    var k1 = Int(py=a[7])
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    tokens.find_lines[data_lines, fill](
        base, s, e, n_chunks, counts, out_ptr, k0, k1
    )
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(None)


def count_rows(a: PythonObject) raises -> PythonObject:
    """Data rows (not blank, not comments) per byte chunk; see `_lines`."""
    return _lines[False, False](a)


def fill_rows(a: PythonObject) raises -> PythonObject:
    """Start of every data row; see `_lines`."""
    return _lines[False, True](a)


def count_data_lines(a: PythonObject) raises -> PythonObject:
    """Lines starting `data_` per byte chunk; see `_lines`."""
    return _lines[True, False](a)


def fill_data_lines(a: PythonObject) raises -> PythonObject:
    """Start of every line starting `data_`; see `_lines`."""
    return _lines[True, True](a)


def tokenise(a: PythonObject) raises -> PythonObject:
    """`tokens.tokenise`: how many rows do not have `ncol` fields.

    a = (base, s, rows, n_rows, ncol, starts, lens, flags, n_chunks, k0, k1).
    """
    var base = BytePtr(unsafe_from_address=Int(py=a[0]))
    var s = Int(py=a[1])
    var rows = I64Ptr(unsafe_from_address=Int(py=a[2]))
    var n_rows = Int(py=a[3])
    var ncol = Int(py=a[4])
    var starts = U32Ptr(unsafe_from_address=Int(py=a[5]))
    var lens = U32Ptr(unsafe_from_address=Int(py=a[6]))
    var flags = BytePtr(unsafe_from_address=Int(py=a[7]))
    var n_chunks = Int(py=a[8])
    var k0 = Int(py=a[9])
    var k1 = Int(py=a[10])
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    var bad = tokens.tokenise(
        base, s, rows, n_rows, ncol, starts, lens, flags, n_chunks, k0, k1
    )
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(bad)


def parse_numeric(a: PythonObject) raises -> PythonObject:
    """`tokens.parse_numeric`.

    a = (base, s, starts, lens, n_rows, ncol, kinds, outs, n_chunks, k0, k1).
    """
    var base = BytePtr(unsafe_from_address=Int(py=a[0]))
    var s = Int(py=a[1])
    var starts = U32Ptr(unsafe_from_address=Int(py=a[2]))
    var lens = U32Ptr(unsafe_from_address=Int(py=a[3]))
    var n_rows = Int(py=a[4])
    var ncol = Int(py=a[5])
    var kinds = BytePtr(unsafe_from_address=Int(py=a[6]))
    var outs = I64Ptr(unsafe_from_address=Int(py=a[7]))
    var n_chunks = Int(py=a[8])
    var k0 = Int(py=a[9])
    var k1 = Int(py=a[10])
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    tokens.parse_numeric(
        base, s, starts, lens, n_rows, ncol, kinds, outs, n_chunks, k0, k1
    )
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(None)


def copy_strings(a: PythonObject) raises -> PythonObject:
    """Copy one column's strings into Arrow buffers.

    a = (base, s, starts, lens, n_rows, offsets, data, n_chunks, k0, k1):
    starts, lens uint32 [n_rows] (the column); offsets int64 [n_rows + 1]
    (where each string goes in `data`).
    """
    var base = BytePtr(unsafe_from_address=Int(py=a[0]))
    var s = Int(py=a[1])
    var starts = U32Ptr(unsafe_from_address=Int(py=a[2]))
    var lens = U32Ptr(unsafe_from_address=Int(py=a[3]))
    var n_rows = Int(py=a[4])
    var offsets = I64Ptr(unsafe_from_address=Int(py=a[5]))
    var data = BytePtr(unsafe_from_address=Int(py=a[6]))
    var n_chunks = Int(py=a[7])
    var k0 = Int(py=a[8])
    var k1 = Int(py=a[9])
    var size = ceildiv(n_rows, n_chunks)
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    for r in range(k0 * size, min(k1 * size, n_rows)):
        var src = base.unsafe_offset(s + Int(starts[unsafe_offset=r]))
        var dst = data.unsafe_offset(Int(offsets[unsafe_offset=r]))
        for i in range(Int(lens[unsafe_offset=r])):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(None)


@export
def PyInit_star_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("star_cpu")
        m.def_function[count_data_lines](
            "count_data_lines", docstring="Count `data_` lines per chunk."
        )
        m.def_function[fill_data_lines](
            "fill_data_lines", docstring="Record where `data_` lines start."
        )
        m.def_function[count_rows]("count_rows", docstring="Count rows per chunk.")
        m.def_function[fill_rows]("fill_rows", docstring="Record where rows start.")
        m.def_function[tokenise]("tokenise", docstring="Split rows into fields.")
        m.def_function[parse_numeric](
            "parse_numeric", docstring="Parse int64 and float64 columns."
        )
        m.def_function[copy_strings](
            "copy_strings", docstring="Copy strings into Arrow buffers."
        )
        return m.finalize()
    except e:
        abort(String("failed to create star_cpu module: ", e))
