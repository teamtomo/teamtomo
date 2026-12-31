"""Data blocks as the text of a STAR file."""

from std.math import ceildiv
from std.sys import num_physical_cores

from max.algorithm import parallelize

from .blocks import Column, DataBlock

comptime ROWS_PER_CHUNK = 4096


def write_block(block: DataBlock, mut text: String) raises:
    """Add a block to `text`: numbers in full, so that reading them gives the
    same values, and text in quotes where it needs them."""
    _check(block)
    text += String("data_", block.name, "\n\n")
    if not block.is_loop:
        for column in block.columns:
            text += String("_", column.name, "\t\t\t")
            _write_value(column, 0, text)
            text += "\n"
        text += "\n\n"
        return
    text += "loop_\n"
    for c in range(len(block.columns)):
        text += String("_", block.columns[c].name, " #", c + 1, "\n")
    var n_rows = block.n_rows()
    var chunks = List[String](
        length=ceildiv(n_rows, ROWS_PER_CHUNK), fill=String()
    )
    var into = chunks.unsafe_ptr()

    def write_rows(k: Int) {imm block, imm into, imm n_rows}:
        var rows = String()
        for r in range(
            k * ROWS_PER_CHUNK, min((k + 1) * ROWS_PER_CHUNK, n_rows)
        ):
            for c in range(len(block.columns)):
                if c > 0:
                    rows += "\t"
                _write_value(block.columns[c], r, rows)
            rows += "\n"
        into[unsafe_offset=k] = rows^

    parallelize(
        write_rows, len(chunks), max(1, min(num_physical_cores(), len(chunks)))
    )
    for chunk in chunks:
        text += chunk
    text += "\n\n"


def _write_value(column: Column, row: Int, mut text: String):
    if column.is_int():
        text.write(column.values[List[Int64]][row])
    elif column.is_float():
        text.write(column.values[List[Float64]][row])
    else:
        ref value = column.values[List[String]][row]
        if _needs_quotes(value):
            var quote = "'" if '"' in value else '"'
            text.write(quote, value, quote)
        else:
            text.write(value)


def _needs_quotes(value: String) -> Bool:
    if value.byte_length() == 0:
        return True
    var bytes = value.as_bytes()
    if bytes[0] == 34 or bytes[0] == 39:  # " '
        return True
    for byte in bytes:
        if byte == 32 or byte == 9 or byte == 13 or byte == 35:  # blank or #
            return True
    return False


def _check(block: DataBlock) raises:
    """Raise if the block has what a STAR file can't hold."""
    if "\n" in block.name:
        raise Error("the name of a block has a line break: ", block.name)
    var n_rows = block.n_rows()
    if not block.is_loop and len(block.columns) > 0 and n_rows != 1:
        raise Error("block data_", block.name, " isn't a loop, and has rows")
    for column in block.columns:
        if column.name.byte_length() == 0 or len(column.name.split()) != 1:
            raise Error("a column can't be named '", column.name, "'")
        if len(column) != n_rows:
            raise Error(
                "column ",
                column.name,
                " has ",
                len(column),
                " rows, and block data_",
                block.name,
                " has ",
                n_rows,
            )
        if not column.is_string():
            continue
        for value in column.values[List[String]]:
            if "\n" in value or (
                '"' in value and "'" in value and _needs_quotes(value)
            ):
                raise Error(
                    "column ",
                    column.name,
                    " has text that a STAR file can't",
                    " hold: ",
                    value,
                )
