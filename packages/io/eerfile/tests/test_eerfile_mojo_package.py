"""The Mojo package ``eerfile`` as Mojo code uses it, against tifffile.

``eerfile`` shares its decoder, which the other tests cover; these cover the rest
of it: its own TIFF reader, metadata and rendering calls.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import tifffile
from eerfile_test_data import make_movie
from teamtomo_mojo_utils import build
from teamtomo_mojo_utils.testing import MojoDevices

import eerfile
from eerfile._mojo_backend import _kernels, load_error
from eerfile.testing import render_events

MOJO = MojoDevices(load_error)
TESTS_DIR = pathlib.Path(__file__).parent / "_mojo"
PACKAGE_DIR = pathlib.Path(__file__).parents[3] / "mojo" / "eerfile"

pytestmark = pytest.mark.skipif(load_error("cpu") is not None, reason="needs mojo")


@pytest.fixture(scope="module")
def mojo():
    return build.load_extension("eer_file_test", TESTS_DIR, [_kernels._MOJO_DIR])


def reference_frames(path, factor):
    with tifffile.TiffFile(path, superres=factor.bit_length() - 1) as tif:
        return tif.asarray(series=0)


def summed(frames, frames_per_group):
    n = len(frames) // frames_per_group
    groups = frames[: n * frames_per_group].reshape(n, -1, *frames.shape[1:])
    return groups.sum(axis=1, dtype=np.int32)


def assert_renders(
    mojo, path, expected, frames_per_group, factor=1, on_gpu=False, in_memory=False
):
    expected = np.ascontiguousarray(expected, dtype=np.int32)
    got = np.full_like(expected, -1)
    mojo.render(
        str(path),
        (in_memory, on_gpu, frames_per_group, factor),
        (got.ctypes.data, got.size),
    )
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("device", [MOJO.param(d) for d in ("cpu", "cuda", "mps")])
@pytest.mark.parametrize("in_memory", [False, True])
def test_every_encoding_and_super_resolution(mojo, movie, device, in_memory):
    factors = [1, 2, 4, 8]
    best = mojo.describe(str(movie), in_memory)[4]
    for factor in factors[: factors.index(best) + 1]:
        expected = summed(reference_frames(movie, factor), 3)
        assert_renders(mojo, movie, expected, 3, factor, device != "cpu", in_memory)


@pytest.mark.parametrize("in_memory", [False, True])
@pytest.mark.parametrize("bigtiff", [False, True])
@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("integrated", [False, True])
def test_file_layouts(mojo, tmp_path, in_memory, bigtiff, byteorder, integrated):
    image = np.ones((24, 96), dtype=np.uint16) if integrated else None
    path, frames = make_movie(
        tmp_path / "movie.eer",
        "65002-6-1-3",
        bigtiff=bigtiff,
        byteorder=byteorder,
        integrated_image=image,
        orientation=5,
        metadata={"exposureTime": 1.5, "cameraName": "Falcon"},
    )
    n, height, width, orientation, best, metadata = mojo.describe(str(path), in_memory)
    assert (n, height, width, orientation, best) == (len(frames), 24, 96, 5, 2)
    assert metadata["exposureTime"] == "1.5"
    assert metadata["cameraName"] == "Falcon"
    # the events written, as tifffile doesn't read EER from classic TIFF files
    expected = summed(render_events(frames, 24, 96, 2, 1, 3), 2)
    assert_renders(mojo, path, expected, 2, 2, in_memory=in_memory)


def test_frames_in_several_strips_are_refused(mojo, tmp_path):
    path, _ = make_movie(tmp_path / "movie.eer", "65001", rows_per_strip=8)
    with pytest.raises(Exception, match="several strips"):
        mojo.describe(str(path), False)


@pytest.mark.parametrize(
    "test", sorted(path.name for path in (PACKAGE_DIR / "tests").glob("test_*.mojo"))
)
def test_mojo_tests_pass(test):
    mojo_run = pytest.importorskip("mojo.run")
    args = ["run", "-I", str(PACKAGE_DIR / "src"), str(PACKAGE_DIR / "tests" / test)]
    result = mojo_run.subprocess_run_mojo(args, capture_output=True, check=False)
    assert result.returncode == 0, (result.stdout + result.stderr).decode()


@pytest.mark.slow
@pytest.mark.xdist_group("eerfile-real-movie")
@pytest.mark.parametrize("on_gpu", [False, True])
def test_real_movie(mojo, real_movie, on_gpu):
    if on_gpu and all(MOJO.skip_reason(d) for d in ("cuda", "mps")):
        pytest.skip("needs a GPU")
    groups = eerfile.render_groups(real_movie, 40, backend="mojo")
    expected = np.stack([group.numpy() for group in groups])
    assert_renders(mojo, real_movie, expected, 40, on_gpu=on_gpu)
