"""MRC files are read and written as mrcfile does, with and without Mojo."""

import gzip
import struct

import mrcfile
import numpy as np
import pytest

import mrcio
from mrcio import _arrays, _mojo_backend, _write
from mrcio.header import MODES

# mrcfile<=1.5.4 sets ndarray.dtype, deprecated in numpy>=2.5
pytestmark = pytest.mark.filterwarnings(
    "ignore:Setting the dtype on a NumPy array:DeprecationWarning"
)
mojo_error = _mojo_backend.KERNELS.load_error("cpu")
DTYPES = ["int8", "int16", "uint16", "float16", "float32", "complex64"]
SHAPES = {"image": (37, 53), "volume": (5, 37, 53), "volumes": (2, 5, 37, 53)}


@pytest.fixture(params=["mojo", "numpy"], autouse=True)
def backend(request, monkeypatch):
    """Each test runs with the kernels, in chunks that are tiny, and without."""
    if request.param == "mojo":
        if mojo_error is not None:
            pytest.skip(f"needs mojo: {mojo_error}")
    else:
        monkeypatch.setattr(_arrays, "read_kernel", lambda: None)
        monkeypatch.setattr(_write, "write_kernel", lambda: None)
    monkeypatch.setattr(_arrays, "_CHUNK", 1000)
    monkeypatch.setattr(_arrays, "_BUFFER", 300)
    monkeypatch.setattr(_write, "_CHUNK", 1000)
    return request.param


def values(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    if dtype == "complex64":
        parts = rng.normal(size=(2, *shape))
        return (parts[0] + 1j * parts[1]).astype(dtype)
    if np.dtype(dtype).kind == "f":
        return rng.normal(5, 3, shape).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(info.min, info.max, shape, dtype, endpoint=True)


def write_with_mrcfile(path, data, **attributes):
    with mrcfile.new(path, data, overwrite=True) as mrc:
        for name, value in attributes.items():
            setattr(mrc.header, name, value)
    return path


def assert_same(array, expected):
    assert array.dtype == expected.dtype
    assert array.dtype.isnative
    np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_reads_what_mrcfile_writes(tmp_path, dtype, shape):
    data = values(shape, dtype)
    path = write_with_mrcfile(tmp_path / "file.mrc", data)
    assert_same(mrcio.read(path), data)
    assert_same(mrcio.read(path, threads=1), data)
    np.testing.assert_array_equal(mrcio.memmap(path), data)
    header = mrcio.read_header(path)
    assert (header.shape, header.dtype) == (shape, data.dtype)
    if dtype != "complex64":
        assert_same(mrcio.read(path, dtype="float32"), data.astype("float32"))
        assert_same(mrcio.read(path, dtype="float64"), data.astype("float64"))


@pytest.mark.parametrize("dtype", DTYPES)
def test_reads_the_other_byte_order(tmp_path, dtype):
    data = values((5, 37, 53), dtype)
    path = tmp_path / "big.mrc"
    path.write_bytes(big_endian(data))
    assert_same(mrcio.read(path), data)
    assert mrcio.read_header(path).byte_order == ">"
    if dtype != "complex64":
        assert_same(mrcio.read(path, dtype="float32"), data.astype("float32"))
        # a wrong machine stamp doesn't matter
        raw = bytearray(path.read_bytes())
        raw[212:216] = b"\x44\x44\0\0"
        path.write_bytes(raw)
        assert_same(mrcio.read(path), data)


def big_endian(data, mode=None):
    """A minimal big-endian file, of an old kind: no origin, labels or MAP."""
    nz, ny, nx = data.shape
    if mode is None:
        mode = [m for m, name in MODES.items() if name == data.dtype.name][-1]
    raw = bytearray(1024)
    struct.pack_into(">10i6f3i", raw, 0, nx, ny, nz, mode, 0, 0, 0, nx, ny, nz,
                     nx, ny, nz, 90, 90, 90, 1, 2, 3)  # fmt: skip
    struct.pack_into(">i", raw, 88, 1)
    raw[212:214] = b"\x11\x11"
    return bytes(raw) + data.astype(data.dtype.newbyteorder(">")).tobytes()


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mrcfile_reads_what_is_written(tmp_path, dtype, shape):
    data = values(shape, dtype)
    path, theirs = tmp_path / "file.mrc", tmp_path / "theirs.mrc"
    mrcio.write(path, data, pixel_size=1.5, origin=(3, 2, 1)[-len(shape) :])
    write_with_mrcfile(theirs, data)
    if dtype != "float16":  # of which its validator's sums overflow
        assert mrcfile.validate(path)
    with mrcfile.open(path) as mrc, mrcfile.open(theirs) as expected:
        assert_same(np.asarray(mrc.data), data)
        assert mrc.voxel_size.tolist() == (1.5, 1.5, 1.5)
        assert mrc.header.origin.x == 1
        assert mrc.header.origin.y == 2
        for name in ("nx", "ny", "nz", "mx", "my", "mz", "ispg"):
            assert mrc.header[name] == expected.header[name]
        for name in ("dmin", "dmax", "dmean", "rms"):
            # mrcfile's are single precision sums
            want = float(expected.header[name])
            assert float(mrc.header[name]) == pytest.approx(want, rel=1e-4, abs=1e-2)
    assert_same(mrcio.read(path), data)


@pytest.mark.parametrize("dtype", ["int8", "int16", "uint16", "float16", "float32"])
def test_statistics_are_exact(tmp_path, dtype):
    data = values((5, 37, 53), dtype)
    if dtype == "float32":
        data += 1e6  # a mean much larger than the deviations
    mrcio.write(tmp_path / "file.mrc", data)
    header = mrcio.read_header(tmp_path / "file.mrc")
    wide = data.astype("float64")
    assert header.minimum == wide.min()
    assert header.maximum == wide.max()
    assert header.mean == pytest.approx(wide.mean(), rel=1e-6)
    assert header.rms == pytest.approx(wide.std(), rel=1e-6)


@pytest.mark.parametrize("where", [0, 1234, -1])
def test_statistics_of_nan_are_nan(tmp_path, where):
    data = values((5, 37, 53), "float32")
    data.flat[where] = np.nan
    mrcio.write(tmp_path / "file.mrc", data)
    header = mrcio.read_header(tmp_path / "file.mrc")
    assert np.isnan([header.minimum, header.maximum, header.mean, header.rms]).all()


def test_header_of_written_file(tmp_path):
    path = tmp_path / "file.mrc"
    data = values((4, 6, 8), "float32")
    labels = ("one", "two")
    mrcio.write(path, data, pixel_size=(3, 2, 1), origin=(30, 20, 10), labels=labels,
                extended_header=b"x" * 77, exttype="TEST")  # fmt: skip
    header = mrcio.read_header(path)
    assert header.pixel_size == (3, 2, 1)
    assert header.origin == (30, 20, 10)
    assert header.labels == labels
    assert (header.exttype, header.extended_header) == ("TEST", b"x" * 77)
    assert header.space_group == 1
    assert_same(mrcio.read(path), data)
    mrcio.write(path, data, image_stack=True, overwrite=True)
    assert mrcio.read_header(path).space_group == 0
    mrcio.write(path, data[0], pixel_size=(2, 1), overwrite=True)
    assert mrcio.read_header(path).pixel_size == (2, 1)


def test_axes_that_are_not_xyz(tmp_path):
    # columns along z, rows along x, sections along y
    data = values((4, 6, 8), "float32")
    path = write_with_mrcfile(tmp_path / "file.mrc", data, mapc=3, mapr=1, maps=2)
    with mrcfile.open(path, "r+") as mrc:
        mrc.header.mx, mrc.header.my, mrc.header.mz = 6, 4, 8
        mrc.header.cella = (6 * 1.0, 4 * 2.0, 8 * 3.0)
        mrc.header.origin = (10, 20, 30)
    header = mrcio.read_header(path)
    assert header.pixel_size == (2, 1, 3)
    assert header.origin == (20, 10, 30)


@pytest.mark.parametrize("dtype", ["int8", "float32"])
def test_sections(tmp_path, dtype):
    data = values((7, 37, 53), dtype)
    path = write_with_mrcfile(tmp_path / "file.mrc", data)
    compressed = tmp_path / "file.mrc.gz"
    compressed.write_bytes(gzip.compress(path.read_bytes()))
    for file in (path, compressed):
        assert_same(mrcio.read(file, sections=2), data[2])
        assert_same(mrcio.read(file, sections=-1), data[-1])
        assert_same(mrcio.read(file, sections=slice(2, 5)), data[2:5])
        assert_same(mrcio.read(file, sections=slice(5, 2)), data[5:2])
        some = mrcio.read(file, sections=slice(-2, None), dtype="float32")
        assert_same(some, data[-2:].astype("float32"))
    with pytest.raises(IndexError):
        mrcio.read(path, sections=7)
    with pytest.raises(ValueError, match="consecutive"):
        mrcio.read(path, sections=slice(None, None, 2))


@pytest.mark.parametrize("suffix", [".mrc", ".mrc.gz"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_reads_into_an_array(tmp_path, dtype, suffix):
    data = values((5, 37, 53), dtype)
    path = tmp_path / f"file{suffix}"
    mrcio.write(path, data)
    for into in (dtype, "complex64" if dtype == "complex64" else "float32", "float64"):
        if (dtype, into) == ("complex64", "float64"):
            continue
        out = np.full(data.shape, 7, into)
        assert mrcio.read(path, out=out) is out
        assert_same(out, data.astype(into))
        # the array may be part of another, of which the rest stays as it is
        stack = np.full((4, 37, 53), 7, into)
        mrcio.read(path, sections=slice(1, 3), dtype=into, out=stack[1:3])
        assert_same(stack[1:3], data[1:3].astype(into))
        assert (stack[[0, 3]] == 7).all()
    image = np.empty((37, 53), dtype)
    assert mrcio.read(path, sections=-1, out=image) is image
    assert_same(image, data[-1])


def test_reads_the_other_byte_order_into_an_array(tmp_path):
    data = values((5, 37, 53), "int16")
    path = tmp_path / "big.mrc"
    path.write_bytes(big_endian(data))
    for into in ("int16", "float32"):
        out = np.empty(data.shape, into)
        assert mrcio.read(path, out=out) is out
        assert_same(out, data.astype(into))


def test_reads_unusual_modes_into_an_array(tmp_path):
    path = tmp_path / "file.mrc"
    parts = values((3, 8, 10, 2), "int16")
    path.write_bytes(
        big_endian(parts[..., 0], mode=3)[:1024] + parts.astype(">i2").tobytes()
    )
    out = np.empty((3, 8, 10), "complex64")
    assert mrcio.read(path, out=out) is out
    assert_same(out, mrcio.read(path))
    packed = values((3, 8, 5), "uint8")
    path.write_bytes(
        big_endian(np.empty((3, 8, 10), "int8"), mode=101)[:1024] + packed.tobytes()
    )
    for into in ("uint8", "float32"):
        out = np.empty((3, 8, 10), into)
        assert mrcio.read(path, out=out) is out
        assert_same(out, mrcio.read(path, dtype=into))


def test_arrays_that_cant_be_read_into(tmp_path):
    path = tmp_path / "file.mrc"
    data = values((5, 37, 53), "float32")
    mrcio.write(path, data)
    read_only = np.empty(data.shape, "float32")
    read_only.setflags(write=False)
    for out, message in (
        (np.empty((5, 53, 37), "float32"), "shape"),
        (np.empty(data.shape, "float32", order="F"), "C-contiguous"),
        (np.empty((5, 37, 106), "float32")[..., ::2], "C-contiguous"),
        (np.empty(data.shape, np.dtype("float32").newbyteorder()), "byte order"),
        (read_only, "writable"),
        (np.empty(data.shape, "int16"), "can't hold all float32"),
    ):
        with pytest.raises(ValueError, match=message):
            mrcio.read(path, out=out)
    out = np.empty(data.shape, "float16")
    with pytest.raises(ValueError, match="out is float16, and dtype float32"):
        mrcio.read(path, dtype="float32", out=out)
    assert_same(mrcio.read(path, dtype="float16", out=out), data.astype("float16"))


@pytest.mark.parametrize("width", [52, 53])
def test_four_bit_values(tmp_path, width):
    data = np.random.default_rng(0).integers(0, 16, (3, 37, width), np.uint8)
    padded = np.pad(data, ((0, 0), (0, 0), (0, width % 2)))
    packed = padded[..., 0::2] | padded[..., 1::2] << 4
    raw = big_endian(values((3, 37, width), "int8"), mode=101)[:1024]
    path = tmp_path / "file.mrc"
    path.write_bytes(raw + packed.tobytes())
    assert_same(mrcio.read(path), data)
    assert_same(mrcio.read(path, sections=1), data[1])
    assert_same(mrcio.read(path, dtype="float32"), data.astype("float32"))


def test_complex_int16(tmp_path):
    parts = values((3, 37, 2 * 53), "int16")
    raw = bytearray(big_endian(parts, mode=3))
    struct.pack_into(">i", raw, 0, 53)
    path = tmp_path / "file.mrc"
    path.write_bytes(raw)
    expected = parts.astype("float32").view("complex64")
    assert_same(mrcio.read(path), expected)
    assert_same(mrcio.read(path, sections=2), expected[2])


@pytest.mark.parametrize("flags, dtype", [(0, "uint8"), (1, "int8")])
def test_unsigned_bytes_of_imod(tmp_path, flags, dtype):
    data = values((3, 37, 53), dtype)
    path = write_with_mrcfile(tmp_path / "file.mrc", data.view("int8"))
    raw = bytearray(path.read_bytes())
    struct.pack_into("<2i", raw, 152, 1146047817, flags)
    path.write_bytes(raw)
    assert_same(mrcio.read(path), data)
    assert_same(mrcio.read(path, dtype="float32"), data.astype("float32"))


@pytest.mark.parametrize("suffix", [".gz", ".bz2"])
def test_compressed_files(tmp_path, suffix):
    data = values((5, 37, 53), "float32")
    path = tmp_path / f"file.mrc{suffix}"
    mrcio.write(path, data, pixel_size=2)
    assert_same(np.asarray(mrcfile.read(path)), data)
    assert_same(mrcio.read(path), data)
    assert mrcio.read_header(path).pixel_size == (2, 2, 2)
    assert mrcio.read_header(path).maximum == data.max()
    with pytest.raises(ValueError, match="compressed"):
        mrcio.memmap(path)


@pytest.mark.parametrize(
    "given, written",
    [("uint8", "uint16"), ("float64", "float32"), ("bool", "int8"),
     (">f4", "float32"), ("complex128", "complex64")],
)  # fmt: skip
def test_types_that_are_converted(tmp_path, given, written):
    data = (values((37, 53), "int8") > 0).astype(given)
    mrcio.write(tmp_path / "file.mrc", data)
    assert_same(mrcio.read(tmp_path / "file.mrc"), data.astype(written))
    # neither contiguous nor open to changes
    view = data.T[::2]
    view.setflags(write=False)
    mrcio.write(tmp_path / "file.mrc", view, overwrite=True)
    assert_same(mrcio.read(tmp_path / "file.mrc"), view.astype(written))


def test_what_is_refused(tmp_path):
    path = tmp_path / "file.mrc"
    with pytest.raises(TypeError, match="int64"):
        mrcio.write(path, np.zeros((4, 4), "int64"))
    for shape in [(4,), (0, 4), (1, 1, 1, 4, 4)]:
        with pytest.raises(ValueError, match="shape"):
            mrcio.write(path, np.zeros(shape, "float32"))
    with pytest.raises(ValueError, match="labels"):
        mrcio.write(path, np.zeros((4, 4), "float32"), labels=["x" * 81])
    assert list(tmp_path.iterdir()) == []
    mrcio.write(path, np.zeros((4, 4), "float32"))
    with pytest.raises(FileExistsError):
        mrcio.write(path, np.ones((4, 4), "float32"))
    assert mrcio.read(path).max() == 0


def test_overwriting_a_file_with_itself(tmp_path):
    data = values((5, 37, 53), "float32")
    path = tmp_path / "file.mrc"
    mrcio.write(path, data)
    mrcio.write(path, mrcio.memmap(path), overwrite=True)
    assert_same(mrcio.read(path), data)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("dtype", [None, "float32"])
def test_files_that_are_not_whole(tmp_path, dtype):
    path = write_with_mrcfile(tmp_path / "file.mrc", values((5, 37, 53), "int8"))
    raw = path.read_bytes()
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match=r"file\.mrc: the file ends before"):
        mrcio.read(path, dtype=dtype)
    path.write_bytes(raw[:1000])
    with pytest.raises(ValueError, match="shorter than an MRC header"):
        mrcio.read(path)
    path.write_bytes(b"not an MRC file " * 100)
    with pytest.raises(ValueError, match="not an MRC file"):
        mrcio.read_header(path)
