import time
from os.path import join as join_path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from _starfile_constants import loop_simple, postprocess, test_df
from _starfile_utils import generate_large_star_file

import starfile.writer
from starfile.parser import StarParser
from starfile.writer import StarWriter, format_cell


@pytest.mark.parametrize("path", [loop_simple, postprocess], ids=lambda p: p.stem)
def test_fixed_width_round_trip(path, tmp_path):
    expected = StarParser(path).data_blocks
    StarWriter(expected, tmp_path / "test.star").write()
    actual = StarParser(tmp_path / "test.star").data_blocks
    assert list(actual) == list(expected)
    for name, block in expected.items():
        if isinstance(block, pd.DataFrame):
            pd.testing.assert_frame_equal(actual[name], block, atol=1e-6)
        else:
            assert actual[name] == block


def test_create_from_dataframes(tmp_path):
    StarWriter([test_df, test_df], tmp_path / "from_list.star").write()
    assert len(StarParser(tmp_path / "from_list.star").data_blocks) == 2


def test_can_write_non_zero_indexed_one_row_dataframe():
    # see PR #13 - https://github.com/alisterburt/starfile/pull/13
    df = pd.DataFrame([[1, 2, 3]], columns=["A", "B", "C"])
    df.index += 1

    with TemporaryDirectory() as directory:
        filename = join_path(directory, "test.star")
        StarWriter(df, filename).write()
        with open(filename) as output_file:
            output = output_file.read()

    expected_header = "_A #1\n_B #2\n_C #3\n"
    assert expected_header in output
    # default writer output is fixed-width, so don't depend on the separator
    data_line = output.split(expected_header)[1].splitlines()[0]
    assert data_line.split() == ["1", "2", "3"]


@pytest.mark.parametrize(
    "quote_character, quote_all_strings, num_quotes",
    [('"', False, 6), ('"', True, 8), ("'", False, 6), ("'", True, 8)],
)
def test_string_quoting_loop_datablock(
    quote_character, quote_all_strings, num_quotes, tmp_path
):
    df = pd.DataFrame(
        [[1, "nospace", "String with space", " ", ""]],
        columns=[
            "a_number",
            "string_without_space",
            "string_space",
            "just_space",
            "empty_string",
        ],
    )

    filename = tmp_path / "test.star"
    StarWriter(
        df,
        filename,
        quote_character=quote_character,
        quote_all_strings=quote_all_strings,
    ).write()

    # Test for the appropriate number of quotes
    with open(filename) as f:
        star_content = f.read()
        assert star_content.count(quote_character) == num_quotes

    s = StarParser(filename)
    assert df.equals(s.data_blocks[""])


@pytest.mark.slow
def test_writing_speed(tmp_path):
    start = time.time()
    generate_large_star_file(tmp_path / "large.star")
    end = time.time()

    # Check that execution takes less than a second
    # relaxed to 1.5s as runners appear to have become slower...
    assert end - start < 1.5


@pytest.mark.parametrize(
    "quote_character, quote_all_strings, num_quotes",
    [('"', False, 6), ('"', True, 8), ("'", False, 6), ("'", True, 8)],
)
def test_string_quoting_simple_datablock(
    quote_character, quote_all_strings, num_quotes, tmp_path
):
    o = {
        "a_number": 1,
        "string_without_space": "nospace",
        "string_space": "String with space",
        "just_space": " ",
        "empty_string": "",
    }

    filename = tmp_path / "test.star"
    StarWriter(
        o,
        filename,
        quote_character=quote_character,
        quote_all_strings=quote_all_strings,
    ).write()

    # Test for the appropriate number of quotes
    with open(filename) as f:
        star_content = f.read()
        assert star_content.count(quote_character) == num_quotes

    s = StarParser(filename)
    assert o == s.data_blocks[""]


def test_no_filename_error():
    with pytest.raises(ValueError):
        StarWriter(test_df).write()


@pytest.mark.parametrize("separator", [None, "\t"])
def test_float_format_and_na_rep(separator):
    df = pd.DataFrame(
        {
            "float": [1.23456789, np.nan],
            "float32": np.array([0.5, -2.0], dtype=np.float32),
            "integer": [1, 2],
            "mixed": [0.123, None],
        }
    ).astype({"mixed": object})

    def cells(**kwargs):
        text = StarWriter(df, separator=separator, **kwargs).to_string()
        return [line.split() for line in text.rstrip().splitlines()[-2:]]

    assert cells() == [
        ["1.234568", "0.500000", "1", "0.123000"],
        ["<NA>", "-2.000000", "2", "<NA>"],
    ]
    assert cells(float_format="%.2f", na_rep="missing") == [
        ["1.23", "0.50", "1", "0.12"],
        ["missing", "-2.00", "2", "missing"],
    ]


def write_rows_with_pandas(monkeypatch):
    """Format loop blocks with pandas, as for formats polars can't reproduce."""
    monkeypatch.setattr(starfile.writer, "_polars_loop_body", lambda *a, **k: None)


@pytest.fixture(params=["polars", "pandas"])
def loop_writer(request, monkeypatch):
    """Write loop blocks with polars, or with pandas."""
    if request.param == "pandas":
        write_rows_with_pandas(monkeypatch)
    return request.param


def mixed_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "float": [1.23456789, np.nan, -0.0, 1e20, np.inf],
            "float32": np.array([0.5, -2.0, 0.1, 3.0, 1.0], dtype=np.float32),
            "integer": [1, 2, -3, 4, 5],
            "unsigned": np.array([1, 2, 3, 4, 5], dtype=np.uint8),
            "boolean": [True, False, True, False, True],
            "string": ["a b", "", "plain", None, "x"],
            "pd_string": pd.array(["a b", "", "plain", None, "x"], dtype="string"),
            "nullable_int": pd.array([1, None, 3, 4, 5], dtype="Int64"),
            "mixed": [0.123, None, "text", 7, "two words"],
        }
    )


def cell_by_cell(df: pd.DataFrame, **kwargs) -> list[list[str]]:
    return [[format_cell(x, **kwargs) for x in row] for row in df.itertuples(False)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"float_format": "%.2f", "na_rep": "missing"},
        {"quote_all_strings": True, "quote_character": "'"},
        {"float_format": "%.3e"},
    ],
)
def test_loop_block_matches_format_cell(loop_writer, kwargs):
    df = mixed_dataframe()
    text = StarWriter(df, separator="\t", **kwargs).to_string()
    rows = [line.split("\t") for line in text.rstrip("\n").splitlines()[-len(df) :]]
    assert rows == cell_by_cell(df, **kwargs)


def test_polars_and_pandas_write_the_same_file(monkeypatch):
    df = mixed_dataframe()
    with_polars = StarWriter(df, separator="\t").to_string()
    write_rows_with_pandas(monkeypatch)
    assert StarWriter(df, separator="\t").to_string() == with_polars


def test_write_empty_loop_block(loop_writer, tmp_path):
    df = pd.DataFrame({"a": pd.Series([], dtype=float), "b": pd.Series([], dtype=int)})
    for separator in [None, "\t"]:
        text = StarWriter(df, separator=separator).to_string()
        assert text.endswith("loop_\n_a #1\n_b #2\n\n\n")
