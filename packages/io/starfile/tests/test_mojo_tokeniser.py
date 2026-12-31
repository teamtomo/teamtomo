"""The Mojo tokeniser reads every file as the pandas parser does."""

import numpy as np
import pandas as pd
import pytest
from _starfile_constants import test_data_directory
from teamtomo_mojo_utils import MojoFallbackWarning, MojoNotInstalledError, fallback

import starfile
from starfile import _mojo_backend

mojo_error = _mojo_backend.KERNELS.load_error("cpu")
needs_mojo = pytest.mark.skipif(
    mojo_error is not None, reason=f"Mojo tokeniser unavailable: {mojo_error}"
)

EDGE_CASES = {
    "inline_comment": "data_\nloop_\n_a #1\n_b #2\n1 2 # c\n3 4\n",
    "hash_inside_value": "data_\nloop_\n_a #1\n_b #2\n1 x#y\n3 z\n",
    "na_in_strings": "data_\nloop_\n_a #1\n_b #2\nfoo nan\nbar <NA>\nNaN baz\n",
    "booleans": "data_\nloop_\n_a #1\n_b #2\nTrue 1\nFalse 2\n",
    "boolean_and_text": "data_\nloop_\n_a #1\n_b #2\nTrue 1\nhello 2\n",
    "long_integers": "data_\nloop_\n_a #1\n_b #2\n12345678901234567890 1\n2 3\n",
    "infinity": "data_\nloop_\n_a #1\n_b #2\ninf -inf\n1.0 2.0\n",
    "text_like_infinity": "data_\nloop_\n_a #1\n_b #2\nimg.mrc -I\ninfin in\n",
    "signed_infinity": "data_\nloop_\n_a #1\n_b #2\n+INF a\nInfinity b\n",
    "crlf": "data_x\r\n\r\nloop_\r\n_a #1\r\n_b #2\r\n1 2.5\r\n3 4.5\r\n",
    "indented_data_lines": "  data_first\nloop_\n_a #1\n1\n   data_second\n_k 5\n",
    "empty_quoted": 'data_\nloop_\n_a #1\n_b #2\n"" 1\n"" 2\n',
    "number_and_empty": 'data_\nloop_\n_a #1\n_b #2\n4.0 x\n"" y\n',
    "quoted_numbers": "data_\nloop_\n_a #1\n_b #2\n\"1\" '2.5'\n\"3\" '4'\n",
    "quoted_with_space": "data_\nloop_\n_a #1\n_b #2\n'a b' 1\n'c' 2\n",
    "duplicate_columns": "data_\nloop_\n_a #1\n_a #2\n1 2\n3 4\n",
    "only_comments": "data_\nloop_\n_a #1\n# nothing\n",
    "no_final_newline": "data_\nloop_\n_a #1\n_b #2\n1 2\n3 4",
    "tabs_and_spaces": "data_\nloop_\n_a #1\n_b #2\n\t 1 \t  2.0\n  3\t4.0  \n",
    "signs_and_exponents": "data_\nloop_\n_a #1\n_b #2\n-0.0 1E5\n+3 -2.5e-3\n",
    "empty_block": "data_empty\n\ndata_b\nloop_\n_a #1\n1\n",
    "integers_and_na": "data_\nloop_\n_a #1\n1\nnan\n3\n",
    "all_na": "data_\nloop_\n_a #1\nnan\nNaN\n",
    "unicode": "data_\nloop_\n_a #1\n_b #2\nñandú 1\nü 2\n",
    "lone_signs": "data_\nloop_\n_a #1\n_b #2\n- 1\n+ 2\n",
    "leading_zeros": "data_\nloop_\n_a #1\n_b #2\n007 0.0001\n010 00.5\n",
    "many_digits": "data_\nloop_\n_a #1\n0.1234567890123456789\n123456789012345678.5\n",
    "ragged_rows": "data_\nloop_\n_a #1\n_b #2\n1 2\n3\n",
    "simple_then_loop": "data_g\n_x 1\n_y 'a b'\n_z 2.5\n\ndata_l\nloop_\n_c #1\n1\n",
}
DATA_FILES = sorted(test_data_directory.glob("**/*.star"))


@pytest.fixture(autouse=True)
def _fresh_fallback_warnings(monkeypatch):
    """Each test sees the once-per-process fallback warning afresh."""
    monkeypatch.setattr(fallback, "_warned", set())
    monkeypatch.delenv(fallback.QUIET_ENV, raising=False)
    monkeypatch.delenv(fallback.STRICT_ENV, raising=False)


def read_with_pandas(monkeypatch, filename, **kwargs):
    """`starfile.read` as where the Mojo tokeniser is unavailable."""
    with monkeypatch.context() as patch:
        patch.setattr(_mojo_backend, "kernels", lambda: None)
        return starfile.read(filename, always_dict=True, **kwargs)


def assert_same_blocks(blocks, expected):
    assert list(blocks) == list(expected)
    for name, block in expected.items():
        if isinstance(block, pd.DataFrame):
            assert list(blocks[name].dtypes) == list(block.dtypes), name
            pd.testing.assert_frame_equal(blocks[name], block)
            assert blocks[name].name == block.name
        else:
            assert blocks[name] == block


@needs_mojo
@pytest.mark.parametrize("case", EDGE_CASES)
def test_edge_cases_read_as_with_pandas(case, tmp_path, monkeypatch):
    filename = tmp_path / f"{case}.star"
    filename.write_bytes(EDGE_CASES[case].encode())
    try:
        expected = read_with_pandas(monkeypatch, filename)
    except Exception as error:
        with pytest.raises(type(error)):
            starfile.read(filename, always_dict=True)
        return
    assert_same_blocks(starfile.read(filename, always_dict=True), expected)


@needs_mojo
@pytest.mark.parametrize("filename", DATA_FILES, ids=lambda path: path.name)
def test_test_files_read_as_with_pandas(filename, monkeypatch):
    blocks = starfile.read(filename, always_dict=True)
    assert_same_blocks(blocks, read_with_pandas(monkeypatch, filename))


@needs_mojo
def test_column_types(tmp_path):
    filename = tmp_path / "types.star"
    filename.write_text(
        "data_\nloop_\n_int #1\n_float #2\n_text #3\n_missing #4\n_kept #5\n"
        '1 1.5 foo "" 0001\n-2 nan "two words" 3.0 0002\n'
    )
    df = starfile.read(filename, parse_as_string=["kept"])
    assert df["int"].dtype == np.int64
    assert df["int"].tolist() == [1, -2]
    assert df["float"].dtype == np.float64
    assert df["float"][0] == 1.5 and np.isnan(df["float"][1])
    assert df["text"].tolist() == ["foo", "two words"]
    assert df["missing"].dtype == np.float64 and np.isnan(df["missing"][0])
    assert df["kept"].tolist() == ["0001", "0002"]


@needs_mojo
def test_floats_are_parsed_to_the_nearest_double(tmp_path):
    rng = np.random.default_rng(0)
    exponents = rng.integers(-300, 300, 20000)
    values = np.concatenate(
        [
            rng.standard_normal(20000) * 10.0**exponents,
            rng.uniform(0, 1e4, 20000).round(6),
            [2.2250738585072014e-308, 1.7976931348623157e308, 0.1, 1e23],
            [9007199254740993.0, -0.0],
        ]
    )
    tokens = [repr(float(value)) for value in values] + ["1.0E+05", "+3.5", "-.5"]
    filename = tmp_path / "floats.star"
    filename.write_text("data_\nloop_\n_v #1\n" + "\n".join(tokens) + "\n")
    parsed = starfile.read(filename)["v"].to_numpy()
    expected = np.array([float(token) for token in tokens])
    np.testing.assert_array_equal(parsed.view(np.int64), expected.view(np.int64))


@needs_mojo
def test_threads_give_the_same_result(tmp_path):
    rng = np.random.default_rng(0)
    n = 3 * _mojo_backend._ROWS_PER_CHUNK + 5
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "class": rng.integers(0, 5, n),
            "label": [f"particle {i}" for i in range(n)],
        }
    )
    filename = tmp_path / "many_rows.star"
    starfile.write(df, filename)
    one = starfile.read(filename, threads=1)
    pd.testing.assert_frame_equal(starfile.read(filename, threads=4), one)
    pd.testing.assert_frame_equal(one, df, check_exact=False, atol=1e-6)


def test_threads_must_be_positive(tmp_path):
    filename = tmp_path / "one.star"
    filename.write_text("data_\nloop_\n_a #1\n1\n")
    with pytest.raises(ValueError, match="threads"):
        starfile.read(filename, threads=0)


def test_reads_with_pandas_and_warns_without_mojo(tmp_path, monkeypatch):
    filename = tmp_path / "one.star"
    filename.write_text("data_\nloop_\n_a #1\n_b #2\n1 x\n2 y\n")
    error = MojoNotInstalledError("no mojo here")
    monkeypatch.setattr(_mojo_backend.KERNELS, "load_error", lambda kind: error)
    with pytest.warns(MojoFallbackWarning):
        df = starfile.read(filename)
    assert df["a"].tolist() == [1, 2]
    assert df["b"].tolist() == ["x", "y"]
