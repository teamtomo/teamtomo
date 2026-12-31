"""Split the text of STAR files into tokens, and tokens into values.

Every function works on a range `[k0, k1)` of work chunks, so that callers
spread the chunks over threads of their own: a chunk is a range of bytes
(`find_lines`) or of rows (`tokenise`, `parse_numeric`).

`base` is the file: its bytes must be followed by a NUL byte, which ends the last
line if the file does not. Positions in `base` are int64; the field starts of a
loop block are uint32, relative to its start `s` (so a block is less than 4 GiB).
"""

from std.collections.string import atof
from std.math import ceildiv
from std.utils.numerics import inf, nan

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
comptime LONG_INT: UInt8 = 16  # an integer of 19 digits or more
comptime INFINITE: UInt8 = 32  # inf or infinity, in any case
comptime COMMENT_IN_TOKEN: UInt8 = 64  # x#y: x, then a comment
comptime QUOTE_IN_TOKEN: UInt8 = 128  # x"y: the quote is part of the token

# kinds of column
comptime INT: UInt8 = 0
comptime FLOAT: UInt8 = 1
comptime TEXT: UInt8 = 2

comptime NAN = nan[DType.float64]()
comptime INFINITY = inf[DType.float64]()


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


def find_lines[
    data_lines: Bool, fill: Bool
](
    base: BytePtr,
    s: Int,
    e: Int,
    n_chunks: Int,
    counts: I64Ptr,
    out_ptr: I64Ptr,
    k0: Int,
    k1: Int,
):
    """Count (or record) the rows, or the `data_` lines, of bytes `s` to `e`.

    A row is a line that is neither blank nor a comment. `counts` [n_chunks] is
    written when counting, and holds each chunk's first index in `out_ptr`
    [total], the line starts, when filling.
    """
    var size = ceildiv(e - s, n_chunks)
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
                    out_ptr[unsafe_offset=i + n] = Int64(p)
                n += 1
            p = _next_line(base, p, e)
        comptime if not fill:
            counts[unsafe_offset=k] = Int64(n)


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
        return c1 == 97 and (
            (c0 == 110 and c2 == 110) or (c0 == 78 and c2 == 78)
        )
    return (
        n == 4
        and c0 == 60
        and base[unsafe_offset=p + 1] == 78
        and base[unsafe_offset=p + 2] == 65
        and base[unsafe_offset=p + 3] == 62
    )


@always_inline
def _is_infinity(base: BytePtr, p: Int, n: Int) -> Bool:
    """`inf` or `infinity`, in any case."""
    if n != 3 and n != 8:
        return False
    var word = StaticString("infinity").unsafe_ptr()
    for i in range(n):
        if base[unsafe_offset=p + i] | 32 != word[unsafe_offset=i]:
            return False
    return True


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
        return 0 if int_digits <= 18 else NOT_INT | LONG_INT  # may overflow
    var digits = int_digits
    if j < n and base[unsafe_offset=p + j] == 46:  # .
        j += 1
        var j0 = j
        while j < n and _is_digit(base[unsafe_offset=p + j]):
            j += 1
        digits += j - j0
    if digits == 0:
        if _is_infinity(base, p + i, n - i):
            return NOT_INT | INFINITE
        return NOT_INT | NOT_FLOAT
    if j < n and (
        base[unsafe_offset=p + j] == 101 or base[unsafe_offset=p + j] == 69
    ):
        j += 1
        if j < n and (
            base[unsafe_offset=p + j] == 43 or base[unsafe_offset=p + j] == 45
        ):
            j += 1
        var j0 = j
        while j < n and _is_digit(base[unsafe_offset=p + j]):
            j += 1
        if j == j0:
            return NOT_INT | NOT_FLOAT
    return NOT_INT if j == n else NOT_INT | NOT_FLOAT


def tokenise(
    base: BytePtr,
    s: Int,
    rows: I64Ptr,
    n_rows: Int,
    ncol: Int,
    starts: U32Ptr,
    lens: U32Ptr,
    flags: BytePtr,
    n_chunks: Int,
    k0: Int,
    k1: Int,
) -> Int:
    """Split rows into fields: their starts, lengths and what they rule out.

    `rows` [n_rows] are the row starts; `starts` and `lens` [ncol, n_rows]
    (column-major) locate the fields, without their quotes; `flags`
    [n_chunks, ncol] are what they rule out. Returns how many rows of the chunks
    do not have `ncol` fields.
    """
    var size = ceildiv(n_rows, n_chunks)
    var bad = 0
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
                        if c2 == HASH:
                            fl |= COMMENT_IN_TOKEN
                            break
                        if c2 == DQ or c2 == SQ:
                            fl |= QUOTE_IN_TOKEN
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
    return bad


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
def parse_float(base: BytePtr, p: Int, n: Int) -> Float64:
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
    var c0 = base[unsafe_offset=p]
    var signed = Int(c0 == 45 or c0 == 43)
    if _is_infinity(base, p + signed, n - signed):
        return -INFINITY if c0 == 45 else INFINITY
    var token = StringSpan(
        unsafe_from_utf8=Span[UInt8, MutUntrackedOrigin](
            unsafe_ptr=base.unsafe_offset(p), length=n
        )
    )
    try:
        return atof(token)
    except:
        return NAN


def parse_numeric(
    base: BytePtr,
    s: Int,
    starts: U32Ptr,
    lens: U32Ptr,
    n_rows: Int,
    ncol: Int,
    kinds: BytePtr,
    outs: I64Ptr,
    n_chunks: Int,
    k0: Int,
    k1: Int,
):
    """Parse the int64 and float64 columns of a loop block, chunk by chunk.

    `starts` and `lens` are those of `tokenise`; `kinds` [ncol] says what each
    column is (`INT`, `FLOAT`; any other is skipped), and `outs` [ncol] are the
    addresses of the outputs [n_rows]. Rows are visited in order, all columns of a row
    together, so each chunk of the file is read once.
    """
    var size = ceildiv(n_rows, n_chunks)
    for r in range(k0 * size, min(k1 * size, n_rows)):
        for c in range(ncol):
            var kind = kinds[unsafe_offset=c]
            if kind != INT and kind != FLOAT:
                continue
            var i = c * n_rows + r
            var p = s + Int(starts[unsafe_offset=i])
            var n = Int(lens[unsafe_offset=i])
            var out = Int(outs[unsafe_offset=c])
            if kind == INT:
                I64Ptr(unsafe_from_address=out)[unsafe_offset=r] = _parse_int(
                    base, p, n
                )
            else:
                F64Ptr(unsafe_from_address=out)[unsafe_offset=r] = parse_float(
                    base, p, n
                )
