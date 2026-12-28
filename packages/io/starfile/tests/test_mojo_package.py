"""The Mojo package ``starfile`` as Mojo code uses it, against the Python one."""

import pathlib

import numpy as np
import pandas as pd
import pytest
from teamtomo_mojo_utils import build
from test_mojo_tokeniser import DATA_FILES, EDGE_CASES, mojo_error

import starfile
from starfile import _mojo_backend

pytest.importorskip("max")
pytestmark = pytest.mark.skipif(mojo_error is not None, reason="needs mojo")

PACKAGE_DIR = pathlib.Path(__file__).parents[3] / "mojo" / "starfile"
# read otherwise than pandas does: as text, as floats, and not at all
DIFFERENT = {"booleans", "long_integers", "ragged_rows"}


@pytest.fixture(scope="module")
def mojo():
    tests_dir = pathlib.Path(__file__).parent / "_mojo"
    return build.load_extension("star_file_test", tests_dir, [_mojo_backend._MOJO_DIR])


def assert_reads_as_starfile(mojo, path):
    expected = starfile.read(path, always_dict=True)
    blocks = {name: (is_loop, cols) for name, is_loop, cols in mojo.read(str(path))}
    assert list(blocks) == list(expected)
    for name, block in expected.items():
        is_loop, columns = blocks[name]
        if block is None:
            assert (is_loop, columns) == (False, [])
            continue
        assert is_loop == isinstance(block, pd.DataFrame)
        assert [column[0] for column in columns] == list(block)
        for i, (key, kind, values) in enumerate(columns):
            want = block.iloc[:, i] if is_loop else pd.Series([block[key]])
            assert len(values) == len(want)
            if len(want) == 0:
                continue
            assert kind == {"i": "int", "f": "float"}.get(want.dtype.kind, "string")
            if kind == "string":
                present = want.notna().to_numpy()  # missing text stays as written
                assert np.array(values, object)[present].tolist() == list(want[present])
            else:
                np.testing.assert_array_equal(values, want.to_numpy())


@pytest.mark.parametrize("filename", DATA_FILES, ids=lambda path: path.name)
def test_test_files(mojo, filename, tmp_path):
    assert_reads_as_starfile(mojo, filename)
    # what it writes, starfile reads as the same values
    written = tmp_path / "written.star"
    mojo.rewrite(str(filename), str(written))
    before = starfile.read(filename, always_dict=True)
    after = starfile.read(written, always_dict=True)
    assert list(before) == list(after)
    for name, block in before.items():
        if isinstance(block, pd.DataFrame):
            pd.testing.assert_frame_equal(after[name], block, check_exact=True)
        else:
            assert after[name] == block


@pytest.mark.parametrize("case", sorted(set(EDGE_CASES) - DIFFERENT))
def test_edge_cases(mojo, case, tmp_path):
    path = tmp_path / f"{case}.star"
    path.write_bytes(EDGE_CASES[case].encode())
    assert_reads_as_starfile(mojo, path)


def test_what_is_read_otherwise(mojo, tmp_path):
    path = tmp_path / "file.star"
    path.write_text(EDGE_CASES["booleans"])
    assert mojo.read(str(path))[0][2][0] == ("a", "string", ["True", "False"])
    path.write_text(EDGE_CASES["long_integers"])
    assert mojo.read(str(path))[0][2][0] == ("a", "float", [12345678901234567890.0, 2])
    path.write_text(EDGE_CASES["ragged_rows"])
    with pytest.raises(Exception, match="line 6"):
        mojo.read(str(path))


@pytest.mark.parametrize(
    "test", sorted(path.name for path in (PACKAGE_DIR / "tests").glob("test_*.mojo"))
)
def test_mojo_tests_pass(test):
    mojo_run = pytest.importorskip("mojo.run")
    args = ["run", "-I", str(PACKAGE_DIR / "src"), str(PACKAGE_DIR / "tests" / test)]
    result = mojo_run.subprocess_run_mojo(args, capture_output=True, check=False)
    assert result.returncode == 0, (result.stdout + result.stderr).decode()
