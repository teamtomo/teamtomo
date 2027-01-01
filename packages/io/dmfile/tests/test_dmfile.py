"""DM files are read to exactly the values and tags written into them."""

import pathlib

import numpy as np
import pytest
from dm_writer import IMAGE_TYPES, dm_file, image_tags, write_dm

import dmfile
from dmfile import _arrays, _mojo_backend

mojo_error = _mojo_backend.KERNELS.load_error("cpu")
FORMATS = [(3, "<"), (3, ">"), (4, "<"), (4, ">")]
PACKAGES = pathlib.Path(__file__).parents[3]


@pytest.fixture(params=["mojo", "numpy"], autouse=True)
def backend(request, monkeypatch):
    """Each test runs with the kernels, in chunks that are tiny, and without."""
    if request.param == "mojo":
        if mojo_error is not None:
            pytest.skip(f"needs mojo: {mojo_error}")
    else:
        monkeypatch.setattr(_arrays, "read_kernel", lambda: None)
    monkeypatch.setattr(_arrays, "_CHUNK", 1000)
    monkeypatch.setattr(_arrays, "_BUFFER", 300)


def values(shape, dtype):
    rng = np.random.default_rng(0)
    return (rng.normal(size=shape) * 50 + 60).clip(0, 120).astype(dtype)


def assert_same(array, expected):
    assert array.dtype == expected.dtype
    assert array.dtype.isnative
    np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("version, order", FORMATS)
@pytest.mark.parametrize("dtype", IMAGE_TYPES)
def test_reads_images(tmp_path, dtype, version, order):
    data = values((37, 53), dtype)
    path = write_dm(tmp_path / "file.dm", [image_tags(data)], version, order)
    assert_same(dmfile.read(path), data)
    assert_same(dmfile.read(path, threads=1), data)
    if np.dtype(dtype).kind != "c":
        assert_same(dmfile.read(path, dtype="float32"), data.astype("float32"))
        assert_same(dmfile.read(path, dtype="float64"), data.astype("float64"))


@pytest.mark.parametrize("order", "<>")
@pytest.mark.parametrize("dtype", IMAGE_TYPES)
def test_reads_into_an_array(tmp_path, dtype, order):
    data = values((37, 53), dtype)
    path = write_dm(tmp_path / "file.dm4", [image_tags(data)], 4, order)
    wide = "complex128" if data.dtype.kind == "c" else "float64"
    for into in (data.dtype, wide):
        out = np.empty(data.shape, into)
        assert dmfile.read(path, out=out) is out
        assert_same(out, data.astype(into))
    if data.dtype.kind != "c":
        # the array may be part of another, of which the rest stays as it is
        stack = np.full((3, 37, 53), 7, "float32")
        dmfile.read(path, dtype="float32", out=stack[1])
        assert_same(stack[1], data.astype("float32"))
        assert (stack[[0, 2]] == 7).all()


def test_arrays_that_cant_be_read_into(tmp_path):
    data = values((37, 53), "float32")
    path = write_dm(tmp_path / "file.dm4", [image_tags(data)])
    read_only = np.empty(data.shape, "float32")
    read_only.setflags(write=False)
    for out, message in (
        (np.empty((53, 37), "float32"), "shape"),
        (np.empty(data.shape, "float32", order="F"), "C-contiguous"),
        (np.empty(data.shape, np.dtype("float32").newbyteorder()), "byte order"),
        (read_only, "writable"),
        (np.empty(data.shape, "int16"), "can't hold all float32"),
    ):
        with pytest.raises(ValueError, match=message):
            dmfile.read(path, out=out)
    out = np.empty(data.shape, "float16")
    with pytest.raises(ValueError, match="out is float16, and dtype float32"):
        dmfile.read(path, dtype="float32", out=out)
    assert dmfile.read(path, dtype="float16", out=out) is out
    assert_same(out, data.astype("float16"))


def test_describes_images(tmp_path):
    stack = values((3, 37, 53), "uint16")
    gain = image_tags(
        stack, [0.5, 0.1, 0.2], ["s", "nm", "µm"], "gain", Voltage=300000.0
    )
    second = values((4, 5), "float32")
    path = write_dm(tmp_path / "file.dm4", [gain, image_tags(second)])
    header = dmfile.read_header(path)
    assert header.version == 4
    assert [image.is_thumbnail for image in header.images] == [True, False, False]
    image = header.image
    assert (image.name, image.shape, image.dtype) == ("gain", (3, 37, 53), "uint16")
    assert image.units == ("s", "nm", "µm")
    assert image.pixel_size == pytest.approx((0.5, 0.1, 0.2))
    assert image.pixel_size_angstroms[0] is None
    assert image.pixel_size_angstroms[1:] == pytest.approx((1, 2000))
    assert image.tags["ImageTags"] == {"Voltage": 300000.0}
    assert_same(dmfile.read(path), stack)
    assert_same(dmfile.read(path, image=2), second)
    with pytest.raises(IndexError):
        dmfile.read(path, image=3)


@pytest.mark.parametrize("order", "<>")
def test_colours(tmp_path, order):
    path = write_dm(tmp_path / "f.dm4", [image_tags(np.eye(3, dtype="f4"))], 4, order)
    thumbnail = dmfile.read(path, image=0)
    assert thumbnail.shape == dmfile.read_header(path).images[0].shape == (4, 6, 4)
    # the second pixel is 0x01020304: alpha, red, green, blue
    assert thumbnail[0, 1].tolist() == [2, 3, 4, 1]
    out = np.empty((4, 6, 4), thumbnail.dtype)
    assert dmfile.read(path, image=0, out=out) is out
    assert_same(out, thumbnail)


def test_an_only_image_is_not_a_thumbnail(tmp_path):
    data = values((4, 5), "float32")
    tags = {"ImageList": [image_tags(data)], "Thumbnails": [{"ImageIndex": 0}]}
    (tmp_path / "file.dm4").write_bytes(dm_file(tags))
    assert_same(dmfile.read(tmp_path / "file.dm4"), data)


@pytest.mark.parametrize("version, order", FORMATS)
def test_tags(tmp_path, version, order):
    large = np.arange(50000, dtype="int32")
    tags = {
        "int": -5,
        "float": 0.25,
        "yes": True,
        "text": "300 kV, 1 µm",
        "no text": "",
        "rectangle": (1.0, 2.0, 3.0, 4.0),
        "list": [1, "two", {"three": 3}],
        "nothing": {},
        "numbers": np.arange(5, dtype="float64"),
        "large": large,
        "partly named": {"": 1, "a": 2},
        "of numbers": {str(kind): np.ones(3, kind) for kind in ("i1", "u1", "i8")},
    }
    path = tmp_path / "file.dm"
    path.write_bytes(dm_file(tags, version, order))
    header = dmfile.read_header(path)
    assert (header.version, header.images) == (version, ())
    read = dict(header.tags)
    np.testing.assert_array_equal(read.pop("numbers"), tags.pop("numbers"))
    np.testing.assert_equal(read.pop("of numbers"), tags.pop("of numbers"))
    left = read.pop("large")
    found = np.fromfile(path, left.dtype, left.size, offset=left.offset)
    np.testing.assert_array_equal(found, tags.pop("large"))
    assert read.pop("partly named") == {"0": 1, "a": 2}
    del tags["partly named"]
    assert read == tags
    with pytest.raises(ValueError, match="holds no image"):
        dmfile.read(path)


@pytest.mark.parametrize("version", [3, 4])
def test_damaged_files(tmp_path, version):
    """Whatever is cut off or changed, the error says which file is damaged."""
    path = tmp_path / "file.dm"
    whole = write_dm(path, [image_tags(values((5, 7), "int16"))], version).read_bytes()
    for size in range(0, len(whole) - 8, 7):
        path.write_bytes(whole[:size])
        with pytest.raises(ValueError, match=r"file\.dm: "):
            dmfile.read(path)
    rng = np.random.default_rng(0)
    for _ in range(300):
        damaged = bytearray(whole)
        damaged[rng.integers(len(whole))] = rng.integers(256)
        path.write_bytes(damaged)
        try:
            dmfile.read(path)
        except ValueError as error:
            assert "file.dm: " in str(error)
    path.write_bytes(b"MM\0*" * 20)
    with pytest.raises(ValueError, match="not a DM3 or DM4 file"):
        dmfile.read(path)


def test_packed_images_are_refused(tmp_path):
    packed = image_tags(values((4, 5), "float32"), kind=5)
    path = write_dm(tmp_path / "file.dm4", [packed])
    with pytest.raises(ValueError, match="type 5"):
        dmfile.read(path)


@pytest.mark.parametrize(
    "ours, theirs",
    [
        ("io/dmfile/src/dmfile/_arrays.py", "io/mrcio/src/mrcio/_arrays.py"),
        ("mojo/dmfile/src/dmfile/arrays.mojo", "mojo/mrcio/src/mrcio/arrays.mojo"),
        ("mojo/dmfile/src/dmfile/files.mojo", "mojo/mrcio/src/mrcio/files.mojo"),
    ],
)
def test_files_shared_with_mrcio_are_the_same(ours, theirs):
    if not (PACKAGES / theirs).exists():
        pytest.skip("mrcio is not in this checkout")
    assert (PACKAGES / ours).read_text() == (PACKAGES / theirs).read_text()
