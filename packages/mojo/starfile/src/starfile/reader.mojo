"""The data blocks of the text of a STAR file."""

from std.math import ceildiv, isnan
from std.sys import num_physical_cores

from max.algorithm import parallelize

from .blocks import Column, DataBlock
from .tokens import (
    FLOAT,
    HAS_EMPTY,
    HAS_NA,
    INT,
    NL,
    NOT_FLOAT,
    NOT_INT,
    TEXT,
    BytePtr,
    I64Ptr,
    find_lines,
    parse_float,
    parse_numeric,
    tokenise,
)

# work per chunk: big enough to be worth handing to a thread, small enough to
# balance them
comptime BYTES_PER_CHUNK = 1 << 20
comptime ROWS_PER_CHUNK = 16384


struct Reader(Movable):
    """Parses the blocks of a STAR file held in memory."""

    var text: List[UInt8]  # and a NUL byte after it
    var size: Int
    var as_strings: List[String]
    var threads: Int

    def __init__(
        out self,
        var text: List[UInt8],
        as_strings: List[String],
        threads: Optional[Int],
    ) raises:
        if threads and threads.value() < 1:
            raise Error("threads must be at least 1, not ", threads.value())
        self.size = len(text)
        self.text = text^
        self.text.append(0)
        self.as_strings = as_strings.copy()
        self.threads = threads.or_else(num_physical_cores())

    def read(mut self) raises -> List[DataBlock]:
        var starts = self._lines[data_lines=True](0, self.size)
        var blocks = List[DataBlock]()
        for i in range(len(starts)):
            var end = Int(starts[i + 1]) if i + 1 < len(starts) else self.size
            blocks.append(self._block(Int(starts[i]), end))
        return blocks^

    # -----------------------------------------------------------------------
    # text
    # -----------------------------------------------------------------------

    def _base(mut self) -> BytePtr:
        return BytePtr(unsafe_from_address=Int(self.text.unsafe_ptr()))

    def _string(self, start: Int, stop: Int) -> String:
        return String(from_utf8_lossy=Span(self.text)[start:stop])

    def _line(self, start: Int, end: Int) -> Tuple[String, Int]:
        """The line at `start`, stripped, and where the next one starts."""
        var stop = start
        while stop < end and self.text[stop] != NL:
            stop += 1
        var line = self._string(start, stop)
        return String(line.strip()), min(stop + 1, end)

    def _line_number(self, position: Int) -> Int:
        var number = 1
        for i in range(position):
            number += Int(self.text[i] == NL)
        return number

    def _lines[data_lines: Bool](mut self, s: Int, e: Int) -> List[Int64]:
        """Starts of the rows, or of the `data_` lines, in bytes `s` to `e`."""
        var n_chunks = max(
            1, min(64 * self.threads, (e - s) // BYTES_PER_CHUNK)
        )
        var firsts = List[Int64](length=n_chunks, fill=0)
        var base = self._base()
        var counts = _pointer(firsts)

        def count(
            k: Int,
        ) {imm base, imm s, imm e, imm n_chunks, imm counts}:
            find_lines[data_lines, False](
                base, s, e, n_chunks, counts, counts, k, k + 1
            )

        parallelize(count, n_chunks, min(self.threads, n_chunks))
        var total: Int64 = 0
        for ref first in firsts:
            var n = first
            first = total
            total += n
        var starts = List[Int64](unsafe_uninit_length=Int(total))
        var into = _pointer(starts)

        def fill(
            k: Int,
        ) {imm base, imm s, imm e, imm n_chunks, imm counts, imm into}:
            find_lines[data_lines, True](
                base, s, e, n_chunks, counts, into, k, k + 1
            )

        if total > 0:
            parallelize(fill, n_chunks, min(self.threads, n_chunks))
        _ = firsts^  # used by address until here
        return starts^

    # -----------------------------------------------------------------------
    # blocks
    # -----------------------------------------------------------------------

    def _block(mut self, start: Int, end: Int) raises -> DataBlock:
        var line = self._line(start, end)
        var name = String(line[0].removeprefix("data_"))
        var at = line[1]
        while at < end:
            line = self._line(at, end)
            if line[0].startswith("loop_"):
                return self._loop(name, line[1], end)
            if line[0].startswith("_"):
                return self._pairs(name, at, end)
            at = line[1]
        return DataBlock(name, is_loop=False)

    def _pairs(
        mut self, name: String, start: Int, end: Int
    ) raises -> DataBlock:
        """A block of `_name value` lines."""
        var rows = List[Int64]()
        var at = start
        while at < end:
            var line = self._line(at, end)
            if line[0].startswith("_"):
                rows.append(Int64(at))
            at = line[1]
        # a chunk per row, for flags of its own
        var fields = self._fields(name, rows, 2, start, end, len(rows))
        var block = DataBlock(name, is_loop=False)
        for r in range(len(rows)):
            var key = String(fields.token(self, 0, r).removeprefix("_"))
            var token = fields.token(self, 1, r)
            var kind = self._kind(key, fields.flags[2 * r + 1])
            if kind == INT:
                block.add_int(key, Int64(atol(token)))
            elif kind == FLOAT and token.byte_length() > 0:
                block.add_float(key, fields.number(self, 1, r))
            else:
                block.add_string(key, token)
        return block^

    def _loop(mut self, name: String, start: Int, end: Int) raises -> DataBlock:
        """A block of `_name #1` lines and rows of values."""
        var block = DataBlock(name)
        var names = List[String]()
        var at = start
        while at < end:
            var line = self._line(at, end)
            if not line[0].startswith("_"):
                break
            names.append(String(line[0].split()[0].removeprefix("_")))
            at = line[1]
        var n_columns = len(names)
        var rows = self._lines[data_lines=False](at, end)
        var n_rows = len(rows)
        if n_rows == 0 or n_columns == 0:
            if n_rows > 0:
                raise Error("loop data_", name, " has rows, but no columns")
            for column in names:
                block.columns.append(Column(column, List[Float64]()))
            return block^

        var n_chunks = max(1, min(64 * self.threads, n_rows // ROWS_PER_CHUNK))
        var fields = self._fields(name, rows, n_columns, at, end, n_chunks)
        var kinds = List[UInt8](capacity=n_columns)
        var ints = List[List[Int64]]()
        var floats = List[List[Float64]]()
        var addresses = List[Int64](length=n_columns, fill=0)
        for c in range(n_columns):
            var flags: UInt8 = 0
            for k in range(n_chunks):
                flags |= fields.flags[k * n_columns + c]
            kinds.append(self._kind(names[c], flags))
            ints.append(
                List[Int64](
                    unsafe_uninit_length=n_rows if kinds[c] == INT else 0
                )
            )
            floats.append(
                List[Float64](
                    unsafe_uninit_length=n_rows if kinds[c] == FLOAT else 0
                )
            )
            if kinds[c] == INT:
                addresses[c] = Int64(Int(ints[c].unsafe_ptr()))
            elif kinds[c] == FLOAT:
                addresses[c] = Int64(Int(floats[c].unsafe_ptr()))
        fields.parse_numbers(self, kinds, addresses)

        for c in range(n_columns):
            if kinds[c] == INT:
                block.columns.append(Column(names[c], ints[c].copy()))
            elif kinds[c] == FLOAT and not (
                fields.has_empty(c) and _all_missing(floats[c])
            ):
                block.columns.append(Column(names[c], floats[c].copy()))
            else:
                block.columns.append(Column(names[c], fields.strings(self, c)))
        return block^

    def _kind(self, column: String, flags: UInt8) -> UInt8:
        """What a column is read as, from what its tokens rule out."""
        if column in self.as_strings:
            return TEXT
        if flags & (NOT_INT | HAS_NA) == 0:
            return INT
        return FLOAT if flags & NOT_FLOAT == 0 else TEXT

    def _fields(
        mut self,
        name: String,
        rows: List[Int64],
        n_columns: Int,
        start: Int,
        end: Int,
        n_chunks: Int,
    ) raises -> _Fields:
        """Split the rows into `n_columns` fields each, or say which can't be.
        """
        if end - start >= 1 << 32:
            raise Error("block data_", name, " is larger than 4 GiB")
        var fields = _Fields(
            start, len(rows), n_columns, n_chunks, self.threads
        )
        if fields.tokenise(self, rows) == 0:
            return fields^
        for r in range(len(rows)):
            var row = _Fields(start, 1, n_columns, 1, 1)
            if row.tokenise(self, [rows[r]]) > 0:
                raise Error(
                    "line ",
                    self._line_number(Int(rows[r])),
                    ", in block data_",
                    name,
                    ", does not have ",
                    n_columns,
                    " values",
                )
        raise Error("block data_", name, " could not be split into columns")


struct _Fields(Movable):
    """Where the fields of some rows are, and what they can be."""

    var start: Int  # `starts` are relative to it
    var n_rows: Int
    var n_columns: Int
    var n_chunks: Int
    var threads: Int
    var starts: List[UInt32]  # [n_columns, n_rows]
    var sizes: List[UInt32]
    var flags: List[UInt8]  # [n_chunks, n_columns]

    def __init__(
        out self,
        start: Int,
        n_rows: Int,
        n_columns: Int,
        n_chunks: Int,
        threads: Int,
    ):
        self.start = start
        self.n_rows = n_rows
        self.n_columns = n_columns
        self.n_chunks = n_chunks
        self.threads = min(threads, n_chunks)
        self.starts = List[UInt32](unsafe_uninit_length=n_rows * n_columns)
        self.sizes = List[UInt32](unsafe_uninit_length=n_rows * n_columns)
        self.flags = List[UInt8](unsafe_uninit_length=n_chunks * n_columns)

    def tokenise(mut self, mut reader: Reader, rows: List[Int64]) -> Int:
        """Find the fields; returns how many rows have too few or too many."""
        var bad = List[Int](length=self.n_chunks, fill=0)
        var base = reader._base()
        var row_starts = I64Ptr(unsafe_from_address=Int(rows.unsafe_ptr()))
        var starts = _pointer(self.starts)
        var sizes = _pointer(self.sizes)
        var flags = _pointer(self.flags)
        var bad_ptr = bad.unsafe_ptr()
        var s = self.start
        var n_rows = self.n_rows
        var n_columns = self.n_columns
        var n_chunks = self.n_chunks

        def split(
            k: Int,
        ) {
            imm base,
            imm s,
            imm row_starts,
            imm n_rows,
            imm n_columns,
            imm starts,
            imm sizes,
            imm flags,
            imm n_chunks,
            imm bad_ptr,
        }:
            bad_ptr[unsafe_offset=k] = tokenise(
                base,
                s,
                row_starts,
                n_rows,
                n_columns,
                starts,
                sizes,
                flags,
                n_chunks,
                k,
                k + 1,
            )

        parallelize(split, n_chunks, self.threads)
        var total = 0
        for n in bad:
            total += n
        return total

    def parse_numbers(
        mut self,
        mut reader: Reader,
        mut kinds: List[UInt8],
        mut outs: List[Int64],
    ):
        """Write the columns of numbers to the addresses `outs`."""
        var base = reader._base()
        var starts = _pointer(self.starts)
        var sizes = _pointer(self.sizes)
        var kinds_ptr = _pointer(kinds)
        var outs_ptr = _pointer(outs)
        var s = self.start
        var n_rows = self.n_rows
        var n_columns = self.n_columns
        var n_chunks = self.n_chunks

        def parse(
            k: Int,
        ) {
            imm base,
            imm s,
            imm starts,
            imm sizes,
            imm n_rows,
            imm n_columns,
            imm kinds_ptr,
            imm outs_ptr,
            imm n_chunks,
        }:
            parse_numeric(
                base,
                s,
                starts,
                sizes,
                n_rows,
                n_columns,
                kinds_ptr,
                outs_ptr,
                n_chunks,
                k,
                k + 1,
            )

        parallelize(parse, n_chunks, self.threads)

    def token(self, reader: Reader, column: Int, row: Int) -> String:
        var i = column * self.n_rows + row
        var start = self.start + Int(self.starts[i])
        return reader._string(start, start + Int(self.sizes[i]))

    def number(mut self, mut reader: Reader, column: Int, row: Int) -> Float64:
        var i = column * self.n_rows + row
        return parse_float(
            reader._base(),
            self.start + Int(self.starts[i]),
            Int(self.sizes[i]),
        )

    def strings(self, reader: Reader, column: Int) -> List[String]:
        """The text of a column."""
        var strings = List[String](length=self.n_rows, fill=String())
        var into = strings.unsafe_ptr()
        var n_rows = self.n_rows
        var size = ceildiv(n_rows, self.n_chunks)

        def copy(
            k: Int,
        ) {imm self, imm reader, imm column, imm into, imm n_rows, imm size}:
            for r in range(k * size, min((k + 1) * size, n_rows)):
                into[unsafe_offset=r] = self.token(reader, column, r)

        parallelize(copy, self.n_chunks, self.threads)
        return strings^

    def has_empty(self, column: Int) -> Bool:
        """Is a field of the column a quoted empty string?"""
        for k in range(self.n_chunks):
            if self.flags[k * self.n_columns + column] & HAS_EMPTY != 0:
                return True
        return False


def _pointer[
    dtype: DType
](mut values: List[Scalar[dtype]]) -> Pointer[
    Scalar[dtype], UntrackedOrigin[mut=True]
]:
    """The address of the values. It does not keep them alive."""
    return Pointer[Scalar[dtype], UntrackedOrigin[mut=True]](
        unsafe_from_address=Int(values.unsafe_ptr())
    )


def _all_missing(values: List[Float64]) -> Bool:
    for value in values:
        if not isnan(value):
            return False
    return True
