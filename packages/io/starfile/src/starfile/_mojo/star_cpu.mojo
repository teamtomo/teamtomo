"""Tokenise and parse STAR files (Python module `star_cpu`).

Compiled on first use (see `starfile/_mojo_backend.py`). Every entry point
takes one tuple `a` of integers -- raw addresses of contiguous buffers, sizes,
and a range `[k0, k1)` of work chunks -- and processes those chunks with the
GIL released, so that Python threads can run several calls at once (the
module needs only `mojo`, not `max`). A chunk is
a range of bytes (`count_rows`, `fill_rows`, `count_data_lines`,
`fill_data_lines`) or of rows (`tokenise`, `parse_numeric`, `copy_strings`).

`base` is the file: its bytes are followed by a NUL byte (CPython guarantees
one after the data of a `bytes` object), which ends the last line if the file
does not. Positions in `base` are int64; the field starts of a loop block are
uint32, relative to its start `s` (so a block is less than 4 GiB).
"""

from std.math import ceildiv
from std.collections.string import atof
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

comptime BytePtr = Pointer[UInt8, UntrackedOrigin[mut=True]]
comptime I64Ptr = Pointer[Int64, UntrackedOrigin[mut=True]]
comptime U32Ptr = Pointer[UInt32, UntrackedOrigin[mut=True]]
comptime F64Ptr = Pointer[Float64, UntrackedOrigin[mut=True]]

comptime NUL: UInt8 = 0
comptime TAB: UInt8 = 9
comptime NL: UInt8 = 10
comptime CR: UInt8 = 13
comptime SP: UInt8 = 32
comptime DQ: UInt8 = 34
comptime HASH: UInt8 = 35
comptime SQ: UInt8 = 39

# what a column's tokens rule out (or out-of-the-ordinary tokens it holds),
# or-ed over its cells: one byte per column and row chunk
comptime NOT_INT: UInt8 = 1
comptime NOT_FLOAT: UInt8 = 2
comptime HAS_NA: UInt8 = 4  # nan, NaN, <NA> or a quoted empty string
comptime HAS_EMPTY: UInt8 = 8  # a quoted empty string
comptime UNUSUAL: UInt8 = 16  # leave the whole block to pandas

comptime NAN = Float64.MAX * 0.0 / 0.0


@always_inline
def _blank(c: UInt8) -> Bool:
    return c == SP or c == TAB or c == CR


@always_inline
def _is_digit(c: UInt8) -> Bool:
    return c >= 48 and c <= 57




# ---------------------------------------------------------------------------
# lines
# ---------------------------------------------------------------------------


@always_inline
def _first_line(base: BytePtr, s: Int, p: Int, end: Int) -> Int:
    """The first line start at or after `p` (lines start at `s` or after NL)."""
    var q = p
    if q > s and base[unsafe_offset=q - 1] != NL:
        while q < end and base[unsafe_offset=q] != NL:
            q += 1
        q += 1
    return q


@always_inline
def _next_line(base: BytePtr, p: Int, e: Int) -> Int:
    var q = p
    while q < e and base[unsafe_offset=q] != NL:
        q += 1
    return q + 1


@always_inline
def _is_row(base: BytePtr, p: Int, e: Int) -> Bool:
    """Does the line at `p` hold data: not blank, not a comment?"""
    var q = p
    while q < e and _blank(base[unsafe_offset=q]):
        q += 1
    if q >= e:
        return False
    var c = base[unsafe_offset=q]
    return c != NL and c != HASH


@always_inline
def _is_data_line(base: BytePtr, p: Int, e: Int) -> Bool:
    """Does the line at `p` start with `data_`, after blanks?"""
    var q = p
    while q < e and _blank(base[unsafe_offset=q]):
        q += 1
    if q + 5 > e:
        return False
    return (
        base[unsafe_offset=q] == 100
        and base[unsafe_offset=q + 1] == 97
        and base[unsafe_offset=q + 2] == 116
        and base[unsafe_offset=q + 3] == 97
        and base[unsafe_offset=q + 4] == 95
    )


def _lines[
    data_lines: Bool, fill: Bool
](a: PythonObject) raises -> PythonObject:
    """Count (or record) the rows -- or `data_` lines -- of `[s, e)`, per byte chunk.

    a = (base, s, e, n_chunks, counts, out, k0, k1): counts int64 [n_chunks]
    (written when counting, read as each chunk's first index when filling),
    out int64 [total] (line starts, when filling).
    """
    var base = BytePtr(unsafe_from_address=Int(py=a[0]))
    var s = Int(py=a[1])
    var e = Int(py=a[2])
    var n_chunks = Int(py=a[3])
    var counts = I64Ptr(unsafe_from_address=Int(py=a[4]))
    var out = I64Ptr(unsafe_from_address=Int(py=a[5]))
    var k0 = Int(py=a[6])
    var k1 = Int(py=a[7])
    var size = ceildiv(e - s, n_chunks)
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    for k in range(k0, k1):
        var end = min(s + (k + 1) * size, e)
        var p = _first_line(base, s, s + k * size, end)
        var n = 0
        var i = Int(counts[unsafe_offset=k])
        while p < end:
            var hit: Bool
            comptime if data_lines:
                hit = _is_data_line(base, p, e)
            else:
                hit = _is_row(base, p, e)
            if hit:
                comptime if fill:
                    out[unsafe_offset=i + n] = Int64(p)
                n += 1
            p = _next_line(base, p, e)
        comptime if not fill:
            counts[unsafe_offset=k] = Int64(n)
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


# ---------------------------------------------------------------------------
# tokens
# ---------------------------------------------------------------------------


@always_inline
def _is_na(base: BytePtr, p: Int, n: Int) -> Bool:
    """`nan`, `NaN` or `<NA>`: the tokens starfile reads as missing."""
    var c0 = base[unsafe_offset=p]
    if n == 3:
        var c1 = base[unsafe_offset=p + 1]
        var c2 = base[unsafe_offset=p + 2]
        return c1 == 97 and ((c0 == 110 and c2 == 110) or (c0 == 78 and c2 == 78))
    return (
        n == 4
        and c0 == 60
        and base[unsafe_offset=p + 1] == 78
        and base[unsafe_offset=p + 2] == 65
        and base[unsafe_offset=p + 3] == 62
    )


def _classify(base: BytePtr, p: Int, n: Int) -> UInt8:
    """What one token (n >= 1) rules out: an int, a float, or neither."""
    if _is_na(base, p, n):
        return NOT_INT | HAS_NA
    var i = 0
    var c0 = base[unsafe_offset=p]
    if c0 == 43 or c0 == 45:  # + -
        i = 1
    var j = i
    while j < n and _is_digit(base[unsafe_offset=p + j]):
        j += 1
    var int_digits = j - i
    if j == n and int_digits > 0:
        # 19+ digits: pandas reads uint64 / float / str; leave it to pandas
        return 0 if int_digits <= 18 else UNUSUAL
    var digits = int_digits
    if j < n and base[unsafe_offset=p + j] == 46:  # .
        j += 1
        var j0 = j
        while j < n and _is_digit(base[unsafe_offset=p + j]):
            j += 1
        digits += j - j0
    if digits == 0:
        # inf, Infinity, ... read by pandas: leave them to it
        var c = base[unsafe_offset=p + i]
        if c == 105 or c == 73:  # i I
            return UNUSUAL
        return NOT_INT | NOT_FLOAT
    if j < n and (base[unsafe_offset=p + j] == 101 or base[unsafe_offset=p + j] == 69):
        j += 1
        if j < n and (base[unsafe_offset=p + j] == 43 or base[unsafe_offset=p + j] == 45):
            j += 1
        var j0 = j
        while j < n and _is_digit(base[unsafe_offset=p + j]):
            j += 1
        if j == j0:
            return NOT_INT | NOT_FLOAT
    return NOT_INT if j == n else NOT_INT | NOT_FLOAT


def tokenise(a: PythonObject) raises -> PythonObject:
    """Split rows into fields: their starts, lengths and what they rule out.

    a = (base, s, rows, n_rows, ncol, starts, lens, flags, n_chunks, k0, k1):
    rows int64 [n_rows] (row starts); starts, lens uint32 [ncol, n_rows]
    (column-major, unquoted contents); flags uint8 [n_chunks, ncol]. Returns
    how many rows of the chunks do not have `ncol` fields.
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
    var size = ceildiv(n_rows, n_chunks)
    var bad = 0
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    for k in range(k0, k1):
        var f = flags.unsafe_offset(k * ncol)
        for c in range(ncol):
            f[unsafe_offset=c] = 0
        for r in range(k * size, min((k + 1) * size, n_rows)):
            var p = Int(rows[unsafe_offset=r])
            var col = 0
            while True:
                while _blank(base[unsafe_offset=p]):
                    p += 1
                var ch = base[unsafe_offset=p]
                if ch == NL or ch == HASH or ch == NUL:
                    break
                var t0: Int
                var t1: Int
                var fl: UInt8
                if ch == DQ or ch == SQ:
                    t0 = p + 1
                    var q = t0
                    while True:
                        var c2 = base[unsafe_offset=q]
                        if c2 == ch or c2 == NL or c2 == NUL:
                            break
                        q += 1
                    t1 = q
                    p = q + 1 if base[unsafe_offset=q] == ch else q
                    if t1 > t0:
                        fl = _classify(base, t0, t1 - t0)
                    else:
                        fl = NOT_INT | HAS_NA | HAS_EMPTY
                else:
                    t0 = p
                    fl = 0
                    while True:
                        var c2 = base[unsafe_offset=p]
                        if _blank(c2) or c2 == NL or c2 == NUL:
                            break
                        if c2 == HASH or c2 == DQ or c2 == SQ:
                            fl = UNUSUAL  # a comment or quote mid-token
                        p += 1
                    t1 = p
                    fl |= _classify(base, t0, t1 - t0)
                if col < ncol:
                    var i = col * n_rows + r
                    starts[unsafe_offset=i] = UInt32(t0 - s)
                    lens[unsafe_offset=i] = UInt32(t1 - t0)
                    f[unsafe_offset=col] = f[unsafe_offset=col] | fl
                col += 1
            if col != ncol:
                bad += 1
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(bad)


# ---------------------------------------------------------------------------
# numbers and strings
# ---------------------------------------------------------------------------


@always_inline
def _parse_int(base: BytePtr, p: Int, n: Int) -> Int64:
    var i = 0
    var c0 = base[unsafe_offset=p]
    if c0 == 45 or c0 == 43:
        i = 1
    var v: Int64 = 0
    while i < n:
        v = v * 10 + Int64(base[unsafe_offset=p + i]) - 48
        i += 1
    return -v if c0 == 45 else v


@always_inline
def _pow10(k: Int) -> Float64:
    """10^k, exact for 0 <= k <= 22 (all are representable)."""
    var d: Float64 = 1.0
    var b: Float64 = 10.0
    var e = k
    while e > 0:
        if e & 1:
            d *= b
        b *= b
        e >>= 1
    return d


@always_inline
def _parse_float(base: BytePtr, p: Int, n: Int) -> Float64:
    """The nearest double to a decimal token; NaN for the NA tokens.

    Plain decimals of up to 15 significant digits are m / 10^k with m and 10^k
    exact doubles, so one correctly rounded division (Clinger's fast path);
    anything else goes to `atof`.
    """
    if n == 0:
        return NAN
    var i = 0
    var c0 = base[unsafe_offset=p]
    if c0 == 45 or c0 == 43:
        i = 1
    var m: UInt64 = 0
    var digits = 0
    var scale = 0
    var after_point = False
    while i < n:
        var c = base[unsafe_offset=p + i]
        if _is_digit(c):
            if digits > 0 or c != 48:
                m = m * 10 + UInt64(c - 48)
                digits += 1
            if after_point:
                scale += 1
        elif c == 46 and not after_point:
            after_point = True
        else:
            break
        i += 1
    if i == n and digits <= 15 and scale <= 22:
        var v = Float64(m)
        if scale > 0:
            v = v / _pow10(scale)
        return -v if c0 == 45 else v
    return _slow_float(base, p, n)


@no_inline
def _slow_float(base: BytePtr, p: Int, n: Int) -> Float64:
    if _is_na(base, p, n):
        return NAN
    var token = StringSlice(
        unsafe_from_utf8=Span[UInt8, MutUntrackedOrigin](
            unsafe_ptr=base.unsafe_offset(p), length=n
        )
    )
    try:
        return atof(token)
    except:
        return NAN


def parse_numeric(a: PythonObject) raises -> PythonObject:
    """Parse the int64 and float64 columns of a loop block, chunk by chunk.

    a = (base, s, starts, lens, n_rows, ncol, kinds, outs, n_chunks, k0, k1):
    kinds uint8 [ncol] (0 int64, 1 float64, other: skip), outs int64 [ncol]
    (output addresses). Rows are visited in order, all columns of a row
    together, so each chunk of the file is read once.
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
    var size = ceildiv(n_rows, n_chunks)
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    for r in range(k0 * size, min(k1 * size, n_rows)):
        for c in range(ncol):
            var kind = kinds[unsafe_offset=c]
            if kind > 1:
                continue
            var i = c * n_rows + r
            var p = s + Int(starts[unsafe_offset=i])
            var n = Int(lens[unsafe_offset=i])
            var out = Int(outs[unsafe_offset=c])
            if kind == 0:
                I64Ptr(unsafe_from_address=out)[unsafe_offset=r] = _parse_int(
                    base, p, n
                )
            else:
                F64Ptr(unsafe_from_address=out)[unsafe_offset=r] = _parse_float(
                    base, p, n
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
