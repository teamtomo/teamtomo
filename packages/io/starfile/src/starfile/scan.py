"""Lazy access to STAR files: read part of a loop block without parsing it all."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from .parser import (
    block_name_from_line,
    heading_from_line,
    loop_data_to_dataframe,
    parse_simple_line,
)

if TYPE_CHECKING:
    from os import PathLike

# A loop block stores the byte position of every n-th row, to seek close to any row.
ROWS_PER_POSITION = 1024


def _is_row(line: bytes) -> bool:
    return line != b"" and not line.startswith(b"#")


class LoopBlock:
    """A loop block of a STAR file whose rows are only parsed when they are read.

    Get one from `starfile.scan`. `len(block)` is its number of rows.

    Parameters
    ----------
    filename : Path
        The STAR file.
    name : str
        Name of the data block.
    parse_as_string : list[str]
        Names of the columns which will not be coerced to numeric values.

    Attributes
    ----------
    name : str
        Name of the data block.
    columns : list[str]
        Names of the columns.
    """

    def __init__(self, filename: Path, name: str, parse_as_string: list[str]):
        self.name = name
        self.columns: list[str] = []
        self._filename = filename
        self._parse_as_string = parse_as_string
        self._n_rows = 0
        self._positions: list[int] = []

    def __len__(self) -> int:
        return self._n_rows

    def __repr__(self) -> str:
        return f"LoopBlock({self.name!r}, rows={len(self)}, columns={self.columns})"

    def _add_row(self, position: int) -> None:
        if self._n_rows % ROWS_PER_POSITION == 0:
            self._positions.append(position)
        self._n_rows += 1

    def read(self, offset: int = 0, limit: int | None = None) -> pd.DataFrame:
        """Read consecutive rows as a dataframe.

        The index is that of the rows in the whole block. Data types are inferred from
        the rows that are read, so a column can be integer in one part of a block and
        float or string in another.

        Parameters
        ----------
        offset : int
            Number of rows to skip.
        limit : int | None
            Maximum number of rows to read. By default, all rows after `offset`.

        Returns
        -------
        pd.DataFrame
            The rows, fewer than `limit` (or none) at the end of the block.
        """
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("offset and limit must not be negative")
        stop = len(self) if limit is None else min(offset + limit, len(self))
        rows: list[str] = []
        if offset < stop:
            position_idx, n_skip = divmod(offset, ROWS_PER_POSITION)
            with open(self._filename, "rb") as file:
                file.seek(self._positions[position_idx])
                lines = filter(_is_row, (line.strip() for line in file))
                selected = islice(lines, n_skip, n_skip + stop - offset)
                rows = [line.decode() for line in selected]
        df = loop_data_to_dataframe(rows, self.columns, self._parse_as_string)
        df.index = pd.RangeIndex(offset, offset + len(df))
        df.name = self.name
        return df

    def iter_chunks(self, chunk_size: int) -> Iterator[pd.DataFrame]:
        """Iterate over the block, reading a number of rows at a time.

        Parameters
        ----------
        chunk_size : int
            Number of rows in each dataframe. The last one can have fewer.

        Yields
        ------
        pd.DataFrame
            The next rows, as returned by `read`.
        """
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        for offset in range(0, len(self), chunk_size):
            yield self.read(offset=offset, limit=chunk_size)


def scan(
    filename: str | PathLike, parse_as_string: list[str] | None = None
) -> dict[str, LoopBlock | dict[str, str | int | float]]:
    """Find the data blocks in a STAR file without parsing the rows of loop blocks.

    Use it to look at the contents of a large file, or to read it in parts. The file
    must not change between scanning it and reading from its loop blocks.

    Parameters
    ----------
    filename : PathLike
        File to scan.
    parse_as_string : list[str] | None
        A list of keys or column names which will not be coerced to numeric values.

    Returns
    -------
    dict[str, LoopBlock | dict[str, str | int | float]]
        The data blocks by name. Basic blocks are dictionaries, as from
        `starfile.read`. Loop blocks are `LoopBlock` objects, which know their
        `columns` and number of rows and read rows with `read(offset, limit)`.
    """
    filename = Path(filename)
    parse_as_string = list(parse_as_string or [])
    blocks: dict[str, LoopBlock | dict[str, str | int | float]] = {}
    name: str | None = None
    loop: LoopBlock | None = None
    in_loop_header = False
    position = 0

    with open(filename, "rb") as file:
        for raw_line in file:
            line_position = position
            position += len(raw_line)
            line = raw_line.strip()

            if line.startswith(b"data_"):
                name, loop = block_name_from_line(line.decode()), None
                blocks.pop(name, None)
            elif loop is not None:
                in_loop_header = in_loop_header and line.startswith(b"_")
                if in_loop_header:
                    loop.columns.append(heading_from_line(line.decode()))
                elif _is_row(line):
                    loop._add_row(line_position)
            elif name is None:
                continue
            elif line.startswith(b"loop_") and name not in blocks:
                loop = LoopBlock(filename, name, parse_as_string)
                blocks[name] = loop
                in_loop_header = True
            elif line.startswith(b"_"):
                key, value = parse_simple_line(line.decode(), parse_as_string)
                block = blocks.setdefault(name, {})
                assert isinstance(block, dict)
                block[key] = value
    return blocks
