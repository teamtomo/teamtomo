"""Module for writing STAR file format."""

from __future__ import annotations

import csv
import re
from collections.abc import Generator
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa

if TYPE_CHECKING:
    from os import PathLike

    from .typing import DataBlock

from .utils import TextBuffer

__version__ = version("starfile")


class StarWriter:
    """Writer object for handling STAR file writing.

    Attributes
    ----------
    data_blocks : DataBlock | dict[str, DataBlock] | list[DataBlock]
        The data blocks to be written to the STAR file.
    filename : Optional[PathLike]
        The path to the output file.
    float_format : str
        The format string for floating-point numbers. By default "%.6f".
    separator : str | None
        The separator to use between columns. If None, then fixed-width columns are
        written. Otherwise, the provided string is used as the separator. By default
        None.
    na_rep : str
        The string to use for missing values. By default "<NA>".
    quote_character : str
        The character to use for quoting strings. By default '"'.
    quote_all_strings : bool
        Whether to quote all strings. By default False.
    """

    def __init__(
        self,
        data_blocks: DataBlock | dict[str, DataBlock] | list[DataBlock],
        filename: str | PathLike | None = None,
        float_format: str = "%.6f",
        separator: str | None = None,
        na_rep: str = "<NA>",
        quote_character: str = '"',
        quote_all_strings: bool = False,
    ) -> None:
        # coerce data
        self.data_blocks = self.coerce_data_blocks(data_blocks)

        self.filename: Path | None = Path(filename) if filename is not None else None
        self.float_format = float_format
        self.sep = separator
        self.na_rep = na_rep
        self.quote_character = quote_character
        self.quote_all_strings = quote_all_strings
        self.buffer = TextBuffer()

    def coerce_data_blocks(
        self, data_blocks: DataBlock | list[DataBlock] | dict[str, DataBlock]
    ) -> dict[str, DataBlock]:
        """Take single, list of, or dict of data blocks and transform to dictionary."""
        if isinstance(data_blocks, pd.DataFrame):
            return coerce_dataframe(data_blocks)
        elif isinstance(data_blocks, dict):
            return coerce_dict(data_blocks)
        elif isinstance(data_blocks, list):
            return coerce_list(data_blocks)
        else:
            raise ValueError(
                f"Expected DataFrame, dict[str, DataFrame] or list[DataFrame], "
                f"got {type(data_blocks)}"
            )

    def lines(self) -> Generator[str, None, None]:
        """Generator for the lines in this .star file data."""
        yield package_info()
        yield ""
        yield ""
        yield from self.data_block_generator()

    def to_string(self) -> str:
        """Convert the .star file data to a string."""
        return "".join(line + "\n" for line in self.lines())

    def write(self) -> None:
        """Write the .star file data to the held 'filename' attribute."""
        if self.filename is None:
            raise ValueError("Cannot write nameless file!")
        self.filename.write_text(self.to_string())

    def data_block_generator(self) -> Generator[str, None, None]:
        """Generator to convert each held data block into string representations."""
        for block_name, block in self.data_blocks.items():
            if isinstance(block, dict):
                yield from simple_block(
                    block_name=block_name,
                    data=block,
                    quote_character=self.quote_character,
                    quote_all_strings=self.quote_all_strings,
                )
            elif isinstance(block, pd.DataFrame):
                yield from loop_block(
                    block_name=block_name,
                    df=block,
                    float_format=self.float_format,
                    separator=self.sep,
                    na_rep=self.na_rep,
                    quote_character=self.quote_character,
                    quote_all_strings=self.quote_all_strings,
                )


def coerce_dataframe(df: pd.DataFrame) -> dict[str, DataBlock]:
    """Coerce a pandas DataFrame into a dict of data blocks."""
    if hasattr(df, "name") and df.name:
        # if the DataFrame has a name, use it as the key
        return {df.name: df}
    return {"": df}


def coerce_dict(
    data_blocks: DataBlock | dict[str, DataBlock],
) -> dict[str, DataBlock]:
    """Coerce dict into dict of data blocks."""
    # check if data is already Dict[str, DataBlock]
    for _, v in data_blocks.items():
        if type(v) in (dict, pd.DataFrame):
            return data_blocks  # type: ignore[return-value]
    # coerce if not
    return {"": data_blocks}


def coerce_list(
    data_blocks: list[DataBlock],
) -> dict[str, DataBlock]:
    """Coerce a list of DataFrames into a dict."""
    return {f"{idx}": df for idx, df in enumerate(data_blocks)}


def package_info() -> str:
    """Return package info header line."""
    date = datetime.now().strftime("%d/%m/%Y")
    time = datetime.now().strftime("%H:%M:%S")
    return (
        "# Created by the starfile Python package "
        f"(version {__version__}) at {time} on {date}"
    )


def quote(
    x: Any, *, quote_character: str = '"', quote_all_strings: bool = False
) -> str:
    """Quote a value if it's a string meeting certain conditions."""
    if isinstance(x, str) and (quote_all_strings or " " in x or not x):
        return f"{quote_character}{x}{quote_character}"
    return str(x)


def format_cell(
    x: Any,
    *,
    float_format: str = "%.6f",
    na_rep: str = "<NA>",
    quote_character: str = '"',
    quote_all_strings: bool = False,
) -> str:
    """Represent one value of a loop block as a string."""
    if x is None or (pd.api.types.is_scalar(x) and pd.isna(x)):
        return na_rep
    if isinstance(x, float | np.floating):
        return float_format % x
    return quote(
        x, quote_character=quote_character, quote_all_strings=quote_all_strings
    )


_ARROW_STRING = pd.StringDtype("pyarrow")


def _is_numpy_kind(dtype: Any, kinds: str) -> bool:
    """Whether `dtype` is a plain (not nullable) numpy dtype of one of `kinds`."""
    return isinstance(dtype, np.dtype) and dtype.kind in kinds


def format_column(
    column: pd.Series,
    *,
    float_format: str = "%.6f",
    na_rep: str = "<NA>",
    quote_character: str = '"',
    quote_all_strings: bool = False,
) -> pd.Series:
    """Represent each value of a loop block column as a string.

    Gives the same strings as `format_cell` applied to every value, but works on
    whole columns for float, integer, bool and string dtypes.
    """
    dtype = column.dtype
    if _is_numpy_kind(dtype, "f"):
        values = column.to_numpy().tolist()
        formatted = [na_rep if v != v else float_format % v for v in values]
        return pd.Series(formatted, index=column.index, dtype=object)
    if _is_numpy_kind(dtype, "iub"):
        strings = column.to_numpy().astype(str)
        return pd.Series(strings, index=column.index, dtype=object)
    if isinstance(dtype, pd.StringDtype) or (
        pd.api.types.is_object_dtype(dtype)
        and all(isinstance(v, str) for v in column.dropna())
    ):
        return _quote_strings(
            column.astype(_ARROW_STRING),
            na_rep=na_rep,
            quote_character=quote_character,
            quote_all_strings=quote_all_strings,
        )
    # astype(object) keeps nullable integers as int (map would see floats)
    formatted = [
        format_cell(
            x,
            float_format=float_format,
            na_rep=na_rep,
            quote_character=quote_character,
            quote_all_strings=quote_all_strings,
        )
        for x in column.astype(object)
    ]
    return pd.Series(formatted, index=column.index, dtype=object)


def _quote_strings(
    strings: pd.Series, *, na_rep: str, quote_character: str, quote_all_strings: bool
) -> pd.Series:
    """`quote` every string of an arrow-backed column at once; NA -> `na_rep`."""
    if quote_all_strings:
        needs_quotes = strings.notna()
    else:
        needs_quotes = strings.str.contains(" ", regex=False) | (strings.str.len() == 0)
        needs_quotes = needs_quotes.fillna(False).astype(bool)
    if needs_quotes.any():
        quoted = quote_character + strings + quote_character
        strings = strings.where(~needs_quotes, quoted)
    return strings.fillna(na_rep)


def _pandas_loop_body(
    df: pd.DataFrame,
    *,
    float_format: str,
    separator: str | None,
    na_rep: str,
    quote_character: str,
    quote_all_strings: bool,
) -> str:
    """The rows of a loop block, formatted column by column with pandas."""
    string_df = pd.DataFrame(
        {
            idx: format_column(
                df.iloc[:, idx],
                float_format=float_format,
                na_rep=na_rep,
                quote_character=quote_character,
                quote_all_strings=quote_all_strings,
            )
            for idx in range(df.shape[1])
        }
    )
    if separator is None:
        return string_df.to_string(
            header=False,
            index=False,
            max_rows=None,
            max_cols=None,
            line_width=None,
            max_colwidth=None,
            show_dimensions=False,
        )
    return string_df.to_csv(
        header=False,
        index=False,
        sep=separator,
        quoting=csv.QUOTE_NONE,
        escapechar=None,
        lineterminator="\n",
    )


def _polars_loop_body(
    df: pd.DataFrame,
    *,
    float_format: str,
    separator: str,
    na_rep: str,
    quote_character: str,
    quote_all_strings: bool,
) -> str | None:
    """The rows of a loop block, written by polars; None when polars can't.

    polars is used when it is installed, the separator is one byte and
    `float_format` is ``"%.<n>f"``, whose output polars reproduces exactly.
    Float columns are formatted by polars; all other columns are formatted
    as strings first, with `format_column`.
    """
    precision = _fixed_precision(float_format)
    if precision is None or len(separator.encode()) != 1:
        return None
    try:
        import polars as pl
    except ImportError:
        return None

    columns = []
    for idx in range(df.shape[1]):
        column = df.iloc[:, idx]
        name = f"column_{idx}"
        if _is_numpy_kind(column.dtype, "f"):
            values = column.to_numpy(dtype=np.float64)
            columns.append(pl.Series(name, values, nan_to_null=True))
        elif _is_numpy_kind(column.dtype, "iu"):
            columns.append(pl.Series(name, column.to_numpy()))
        else:
            formatted = format_column(
                column,
                float_format=float_format,
                na_rep=na_rep,
                quote_character=quote_character,
                quote_all_strings=quote_all_strings,
            )
            if isinstance(formatted.dtype, pd.StringDtype):
                strings = pa.array(formatted.array)
            else:
                strings = pa.array(formatted.to_numpy(), type=pa.string())
            columns.append(pl.Series(name, strings))
    return pl.DataFrame(columns).write_csv(
        None,
        include_header=False,
        separator=separator,
        line_terminator="\n",
        quote_style="never",
        null_value=na_rep,
        float_precision=precision,
        float_scientific=False,
    )


def _fixed_precision(float_format: str) -> int | None:
    """N for a ``"%.<N>f"`` format, else None."""
    match = re.fullmatch(r"%\.(\d+)f", float_format)
    return int(match.group(1)) if match else None


def simple_block(
    block_name: str,
    data: dict[str, str | int | float],
    quote_character: str = '"',
    quote_all_strings: bool = False,
) -> Generator[str, None, None]:
    """Generate lines for a simple (key-value) data block."""
    yield f"data_{block_name}"
    yield ""
    for k, v in data.items():
        quoted_value = quote(
            v, quote_character=quote_character, quote_all_strings=quote_all_strings
        )
        yield f"_{k}\t\t\t{quoted_value}"
    yield ""
    yield ""


def loop_block(
    block_name: str,
    df: pd.DataFrame,
    float_format: str = "%.6f",
    separator: str | None = None,
    na_rep: str = "<NA>",
    quote_character: str = '"',
    quote_all_strings: bool = False,
) -> Generator[str, None, None]:
    """Generator for producing lines of a loop block from a DataFrame.

    Parameters
    ----------
    block_name : str
        The name of the data block.
    df : pd.DataFrame
        The DataFrame to convert to a loop block.
    float_format : str, optional
        The format string for floating-point numbers, by default '%.6f'.
    separator : str | None, optional
        The separator to use between columns, by default None. When None, a fixed width
        separator is used across all columns.
    na_rep : str, optional
        The string to use for missing values, by default '<NA>'.
    quote_character : str, optional
        The character to use for quoting strings, by default '"'.
    quote_all_strings : bool, optional
        Whether to quote all strings, by default False.
    """
    ### Header
    yield f"data_{block_name}"
    yield ""
    yield "loop_"
    for idx, column_name in enumerate(df.columns, 1):
        yield f"_{column_name} #{idx}"

    ### Data
    if len(df) == 0:
        yield ""
        yield ""
        return
    body = None
    if separator is not None:
        body = _polars_loop_body(
            df,
            float_format=float_format,
            separator=separator,
            na_rep=na_rep,
            quote_character=quote_character,
            quote_all_strings=quote_all_strings,
        )
    if body is None:
        body = _pandas_loop_body(
            df,
            float_format=float_format,
            separator=separator,
            na_rep=na_rep,
            quote_character=quote_character,
            quote_all_strings=quote_all_strings,
        )
    yield body.removesuffix("\n")

    yield ""
    yield ""
