import time
from os.path import join as join_path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from _starfile_constants import loop_simple, postprocess, test_df
from _starfile_utils import generate_large_star_file

from starfile.parser import StarParser
from starfile.writer import StarWriter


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
