"""The Mojo package ``tiffio`` as Mojo code uses it, against the Python one."""

import pathlib

import numpy as np
import pytest
import tifffile
from teamtomo_mojo_utils import build
from test_tiffio import COMPRESSIONS, DTYPES, counts, mojo_error, write

import tiffio
from tiffio import _mojo_backend

pytest.importorskip("max")
pytestmark = pytest.mark.skipif(mojo_error is not None, reason="needs mojo")

PACKAGE_DIR = pathlib.Path(__file__).parents[3] / "mojo" / "tiffio"


@pytest.fixture(scope="module")
def mojo():
    tests_dir = pathlib.Path(__file__).parent / "_mojo"
    return build.load_extension("tiff_file_test", tests_dir, [_mojo_backend._MOJO_DIR])


@pytest.mark.parametrize("byteorder", "<>")
@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_reads_as_tiffio(mojo, tmp_path, dtype, compression, byteorder):
    data = counts((3, 37, 53), dtype)
    path = tmp_path / "movie.tif"
    write(path, data.astype(data.dtype.newbyteorder(byteorder)), compression,
          byteorder=byteorder, bigtiff=byteorder == "<", resolution=(2e8, 1e8),
          resolutionunit="CENTIMETER", description="a movie")  # fmt: skip
    header = tiffio.read_header(path)
    assert mojo.describe(str(path)) == (
        header.shape,
        header.dtype.name,
        header.pixel_size,
        header.orientation,
        header.description,
    )
    np.testing.assert_array_equal(mojo.read(str(path), 0), data.astype("float32"))
    np.testing.assert_array_equal(mojo.read(str(path), 2), data[2:].astype("float32"))


@pytest.mark.parametrize("byteorder, predictor", [("<", 1), (">", 1), (">", 2)])
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
def test_large_strips(mojo, tmp_path, dtype, byteorder, predictor):
    """Images that are one strip each, which several threads unpack together."""
    if dtype == "float32" and predictor == 2:
        pytest.skip("differences are of integers")
    data = np.random.default_rng(0).normal(100, 30, (1, 1500, 1400)).astype(dtype)
    path = tmp_path / "gain.tif"
    write(path, data.astype(data.dtype.newbyteorder(byteorder)), rows=1500,
          byteorder=byteorder, predictor=predictor)  # fmt: skip
    found = mojo.read(str(path), 0)
    np.testing.assert_array_equal(found, data.astype("float32"))


@pytest.mark.parametrize("compression", ["lzw", "deflate", "none"])
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32"])
@pytest.mark.parametrize("shape", [(3, 37, 53), (24, 1100, 700)])
def test_tifffile_reads_what_mojo_writes(mojo, tmp_path, shape, dtype, compression):
    path, written = tmp_path / "movie.tif", tmp_path / "written.tif"
    data = counts(shape, dtype)
    tiffio.write(path, data)
    mojo.rewrite(str(path), str(written), compression)
    for read in (tifffile.imread, tiffio.read):
        found = read(written)
        assert found.dtype == data.dtype
        np.testing.assert_array_equal(found, data)
    header = tiffio.read_header(written)
    assert header.compression == compression
    expected = (1.25, 1.25) if dtype == "uint8" else None
    assert header.pixel_size == (expected and pytest.approx(expected, rel=1e-8))


def test_damaged_files(mojo, tmp_path):
    path = tmp_path / "file.tif"
    whole = write(path, counts((2, 9, 31), "uint8", 2)).read_bytes()
    rng = np.random.default_rng(0)
    for i in range(500):
        damaged = bytearray(whole)
        if i % 5 == 0:
            del damaged[rng.integers(len(whole)) :]
        else:
            damaged[rng.integers(len(whole))] = rng.integers(256)
        path.write_bytes(damaged)
        try:
            mojo.read(str(path), 0)
        except Exception as error:
            assert "file.tif" in str(error)


def test_mojo_tests_pass():
    mojo_run = pytest.importorskip("mojo.run")
    result = mojo_run.subprocess_run_mojo(
        ["run", "-I", "src", "tests/test_tiff.mojo"],
        capture_output=True,
        check=False,
        cwd=PACKAGE_DIR,
    )
    assert result.returncode == 0, (result.stdout + result.stderr).decode()
