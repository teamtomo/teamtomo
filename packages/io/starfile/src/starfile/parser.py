from __future__ import annotations

import shlex
from collections.abc import Collection, Iterable
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from starfile import _mojo_backend
from starfile.typing import DataBlock

if TYPE_CHECKING:
    from os import PathLike


class StarParser:
    """Parse the data blocks of a STAR file.

    The file is read once. Loop blocks are split into columns by the Mojo
    tokeniser on ``threads`` threads where it is available, and by pandas
    otherwise; both give the same dataframes.
    """

    filename: Path
    n_blocks_to_read: int | None
    data_blocks: dict[str, DataBlock]
    parse_as_string: list[str]
    threads: int

    def __init__(
        self,
        filename: str | PathLike,
        n_blocks_to_read: int | None = None,
        parse_as_string: list[str] = [],
        threads: int | None = None,
    ):
        filename = Path(filename)
        if not filename.exists():
            raise FileNotFoundError(filename)
        if threads is not None and threads < 1:
            raise ValueError(f"threads must be at least 1, got {threads}")
        self.filename = filename
        self.data_blocks = {}
        self.n_blocks_to_read = n_blocks_to_read
        self.parse_as_string = parse_as_string
        self.threads = _mojo_backend.default_threads() if threads is None else threads
        self._star = _mojo_backend.kernels()
        self.parse_file()

    def parse_file(self):
        raw = self.filename.read_bytes()
        if self._star is not None:
            starts = _mojo_backend.data_lines(self._star, raw, self.threads).tolist()
        else:
            starts = _data_lines(raw)
        for i, start in enumerate(starts):
            if len(self.data_blocks) == self.n_blocks_to_read:
                break
            end = starts[i + 1] if i + 1 < len(starts) else len(raw)
            line, body = _line_at(raw, start, end)
            block_name = line[5:]  # 'data_foo' -> 'foo'
            block = self._parse_data_block(raw, body, end)
            if isinstance(block, pd.DataFrame):
                block.name = block_name
            self.data_blocks[block_name] = block

    def _parse_data_block(self, raw: bytes, pos: int, end: int) -> DataBlock | None:
        """The block in ``raw[pos:end]``: a loop, key-value pairs, or None."""
        while pos < end:
            line, next_pos = _line_at(raw, pos, end)
            if line.startswith("loop_"):
                return self._parse_loop_block(raw, next_pos, end)
            elif line.startswith("_"):
                return self._parse_simple_block(raw, pos, end)
            pos = next_pos
        return None

    def _parse_simple_block(
        self, raw: bytes, pos: int, end: int
    ) -> dict[str, str | int | float]:
        block: dict[str, str | int | float] = {}
        for line in raw[pos:end].decode().splitlines():
            line = line.strip()
            if line.startswith("data"):
                break
            elif line.startswith("_"):  # '_foo bar'
                key, value = parse_simple_line(line, self.parse_as_string)
                block[key] = value
        return block

    def _parse_loop_block(self, raw: bytes, pos: int, end: int) -> pd.DataFrame:
        # header: '_name #1' lines, then blank lines
        loop_column_names: list[str] = []
        while pos < end:
            line, next_pos = _line_at(raw, pos, end)
            if not line.startswith("_"):
                break
            loop_column_names.append(line.split()[0][1:])
            pos = next_pos
        while pos < end:
            line, next_pos = _line_at(raw, pos, end)
            if line:
                break
            pos = next_pos

        if pos >= end:
            n_cols = len(loop_column_names)
            df = pd.DataFrame(np.zeros(shape=(0, n_cols)))
            df.columns = loop_column_names
            return df
        if self._star is not None:
            df = _mojo_backend.read_loop(
                self._star,
                raw,
                pos,
                end,
                loop_column_names,
                self.parse_as_string,
                self.threads,
            )
            if df is not None:
                return df
        return loop_bytes_to_dataframe(
            raw[pos:end], loop_column_names, self.parse_as_string
        )


def loop_data_to_dataframe(
    lines: Iterable[str], column_names: Collection[str], parse_as_string: list[str]
) -> pd.DataFrame:
    """Parse the lines with the rows of a loop block."""
    return loop_bytes_to_dataframe(
        "\n".join(lines).encode(), column_names, parse_as_string
    )


def loop_bytes_to_dataframe(
    loop_data: bytes, column_names: Collection[str], parse_as_string: list[str]
) -> pd.DataFrame:
    """Parse the rows of a loop block with pandas (the fallback without Mojo)."""
    column_names = list(column_names)
    if not loop_data.strip():
        return pd.DataFrame(
            np.zeros(shape=(0, len(column_names))), columns=column_names
        )
    column_name_to_index = {col: idx for idx, col in enumerate(column_names)}
    try:
        df = pd.read_csv(
            BytesIO(loop_data.replace(b"'", b'"')),
            delimiter=r"\s+",
            header=None,
            comment="#",
            dtype={
                column_name_to_index[k]: str
                for k in parse_as_string
                if k in column_names
            },
            keep_default_na=False,
            na_values=["nan", "NaN", "<NA>"],
            engine="c",
        )
    except pd.errors.EmptyDataError:  # only comments
        return pd.DataFrame(
            np.zeros(shape=(0, len(column_names))), columns=column_names
        )
    df.columns = column_names

    # Numericise all columns in temporary copy
    df_numeric = df.apply(_apply_numeric)

    # Replace columns that are all NaN with the original columns
    df_numeric[df_numeric.columns[df_numeric.isna().all()]] = df[
        df_numeric.columns[df_numeric.isna().all()]
    ]

    # Replace columns that should be strings
    for col in df.columns:
        df[col] = df_numeric[col] if col not in parse_as_string else df[col]
    return df


def parse_simple_line(
    line: str, parse_as_string: list[str]
) -> tuple[str, str | int | float]:
    """'_foo 1' -> ('foo', 1)."""
    k, v = shlex.split(line)
    key = k[1:]
    return key, v if key in parse_as_string else numericise(v)


def _data_lines(raw: bytes) -> list[int]:
    """Starts of the lines that begin with ``data_``, after blanks.

    ``bytes.find`` jumps between candidates, which is several times faster than
    a multiline regex over a large file.
    """
    starts = []
    pos = 0
    while (i := raw.find(b"data_", pos)) >= 0:
        line_start = raw.rfind(b"\n", 0, i) + 1
        if not raw[line_start:i].strip(b" \t\r"):
            starts.append(line_start)
        newline = raw.find(b"\n", i)
        pos = len(raw) if newline < 0 else newline + 1
    return starts


def _line_at(raw: bytes, pos: int, end: int) -> tuple[str, int]:
    """The stripped line starting at ``pos``, and where the next one starts."""
    newline = raw.find(b"\n", pos, end)
    next_pos = end if newline < 0 else newline + 1
    return raw[pos:next_pos].decode().strip(), next_pos


def block_name_from_line(line: str) -> str:
    """'data_general' -> 'general'."""
    return line[5:]


def heading_from_line(line: str) -> str:
    """'_rlnSpectralIndex #1' -> 'rlnSpectralIndex'."""
    return line.split()[0][1:]


def numericise(value: str) -> str | int | float:
    try:
        # Try to convert the string value to an integer
        value = int(value)  # type: ignore[assignment]
    except ValueError:
        try:
            # If it's not an integer, try to convert it to a float
            value = float(value)  # type: ignore[assignment]
        except ValueError:
            # If it's not a float either, leave it as a string
            value = value
    return value


def _apply_numeric(col: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(col)
    except ValueError:
        return col
