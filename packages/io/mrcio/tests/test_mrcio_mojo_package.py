"""The Mojo package ``mrcio`` as Mojo code uses it, against the Python one."""

import pathlib

import numpy as np
import pytest
from teamtomo_mojo_utils import build
from test_mrcio import DTYPES, big_endian, mojo_error, values

import mrcio
from mrcio import _mojo_backend

pytest.importorskip("max")
pytestmark = pytest.mark.skipif(mojo_error is not None, reason="needs mojo")

PACKAGE_DIR = pathlib.Path(__file__).parents[3] / "mojo" / "mrcio"


@pytest.fixture(scope="module")
def mojo():
    tests_dir = pathlib.Path(__file__).parent / "_mojo"
    return build.load_extension("mrc_file_test", tests_dir, [_mojo_backend._MOJO_DIR])


@pytest.mark.parametrize("dtype", [d for d in DTYPES if d != "complex64"])
def test_reads_and_writes_as_mrcio(mojo, tmp_path, dtype):
    path, rewritten = tmp_path / "file.mrc", tmp_path / "rewritten.mrc"
    data = values((5, 37, 53), dtype)
    mrcio.write(path, data, pixel_size=1.5, origin=(3, 2, 1), labels=("one", "two"),
                extended_header=b"x" * 77, exttype="TEST")  # fmt: skip
    header = mrcio.read_header(path)
    assert mojo.describe(str(path)) == (
        header.shape,
        header.dtype.name,
        list(header.pixel_size),
        list(header.origin),
        header.space_group,
        (header.minimum, header.maximum, header.mean, header.rms),
        list(header.labels),
        header.exttype,
        header.data_offset,
    )
    np.testing.assert_array_equal(mojo.read(str(path)), data.astype("float32"))

    mojo.rewrite(str(path), str(rewritten))
    np.testing.assert_array_equal(mrcio.read(rewritten), data.astype("float32"))
    again = mrcio.read_header(rewritten)
    assert (again.pixel_size, again.space_group) == ((1.5, 1.5, 1.5), 1)
    assert (again.minimum, again.maximum) == (header.minimum, header.maximum)
    assert again.mean == pytest.approx(header.mean, rel=1e-6)
    assert again.rms == pytest.approx(header.rms, rel=1e-6)


def test_reads_the_other_byte_order(mojo, tmp_path):
    data = values((5, 37, 53), "float32")
    path = tmp_path / "big.mrc"
    path.write_bytes(big_endian(data))
    np.testing.assert_array_equal(mojo.read(str(path)), data)


def test_mojo_tests_pass():
    mojo_run = pytest.importorskip("mojo.run")
    args = ["run", "-I", str(PACKAGE_DIR / "src")]
    args.append(str(PACKAGE_DIR / "tests" / "test_mrc.mojo"))
    result = mojo_run.subprocess_run_mojo(args, capture_output=True, check=False)
    assert result.returncode == 0, (result.stdout + result.stderr).decode()
