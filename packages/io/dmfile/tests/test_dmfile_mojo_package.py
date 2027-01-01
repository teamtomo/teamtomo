"""The Mojo package ``dmfile`` as Mojo code uses it, against the Python one."""

import pathlib

import numpy as np
import pytest
from dm_writer import IMAGE_TYPES, dm_file, image_tags, write_dm
from teamtomo_mojo_utils import build
from test_dmfile import FORMATS, mojo_error, values

import dmfile
from dmfile import ArrayInFile, _mojo_backend

pytest.importorskip("max")
pytestmark = pytest.mark.skipif(mojo_error is not None, reason="needs mojo")

PACKAGE_DIR = pathlib.Path(__file__).parents[3] / "mojo" / "dmfile"
REAL = [t for t in IMAGE_TYPES if np.dtype(t).kind != "c" and t[-5:] != "int64"]


@pytest.fixture(scope="module")
def mojo():
    tests_dir = pathlib.Path(__file__).parent / "_mojo"
    return build.load_extension("dm_file_test", tests_dir, [_mojo_backend._MOJO_DIR])


def flat(tags, path=""):
    """The tags by their names joined with dots."""
    if isinstance(tags, (list, tuple)):
        tags = {str(i): value for i, value in enumerate(tags)}
    if not isinstance(tags, dict):
        return {path: tags}
    found = {}
    for name, value in tags.items():
        found |= flat(value, f"{path}.{name}" if path else name)
    return found


@pytest.mark.parametrize("version, order", FORMATS)
@pytest.mark.parametrize("dtype", REAL)
def test_reads_as_dmfile(mojo, tmp_path, dtype, version, order):
    data = values((3, 37, 53), dtype)
    image = image_tags(data, [0.5, 0.1, 0.2], ["s", "nm", "µm"], "gain", kV=300.0)
    path = write_dm(tmp_path / "file.dm", [image], version, order)
    header = dmfile.read_header(path)
    found_version, images, tags = mojo.describe(str(path))
    assert found_version == version
    assert images == [
        # Mojo has no axis for the colours of the thumbnail
        (i.name, list(i.shape)[:2] if i.is_thumbnail else list(i.shape),
         list(i.pixel_size), list(i.units), i.is_thumbnail)
        for i in header.images
    ]  # fmt: skip
    expected = flat(header.tags)
    assert list(tags) == list(expected)
    for name, value in expected.items():
        if isinstance(value, ArrayInFile):
            value = (value.offset, value.size)
        assert tags[name] == value
    np.testing.assert_array_equal(mojo.read(str(path)), data.astype("float32"))


@pytest.mark.parametrize("version, order", FORMATS)
def test_tags(mojo, tmp_path, version, order):
    tags = {"int": -5, "float": 0.25, "yes": True, "text": "1 µm 🔬", "none": "",
            "rectangle": (1.0, 2.0), "list": [1, "two", {"three": 3}],
            "partly named": {"": 1, "a": 2}}  # fmt: skip
    path = tmp_path / "file.dm"
    path.write_bytes(dm_file(tags, version, order))
    assert mojo.describe(str(path))[2] == flat(dmfile.read_header(path).tags)


def test_damaged_files(mojo, tmp_path):
    path = tmp_path / "file.dm"
    image = image_tags(values((5, 7), "int16"))
    whole = write_dm(path, [image], thumbnail=False).read_bytes()
    for size in range(0, len(whole) - 8, 7):
        path.write_bytes(whole[:size])
        with pytest.raises(Exception, match=r"file\.dm"):
            mojo.read(str(path))
    rng = np.random.default_rng(0)
    for _ in range(300):
        damaged = bytearray(whole)
        damaged[rng.integers(len(whole))] = rng.integers(256)
        path.write_bytes(damaged)
        try:
            mojo.read(str(path))
        except Exception as error:
            assert "file.dm" in str(error)


def test_mojo_tests_pass():
    mojo_run = pytest.importorskip("mojo.run")
    result = mojo_run.subprocess_run_mojo(
        ["run", "-I", "src", "tests/test_dm.mojo"],
        capture_output=True,
        check=False,
        cwd=PACKAGE_DIR,
    )
    assert result.returncode == 0, (result.stdout + result.stderr).decode()
