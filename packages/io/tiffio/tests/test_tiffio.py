"""TIFF files are read to what tifffile writes into them, with and without Mojo."""

import struct
import zlib

import numpy as np
import pytest
import tifffile

import tiffio
from tiffio import _mojo_backend, _strips

mojo_error = _mojo_backend.KERNELS.load_error("cpu")
DTYPES = ["uint8", "int8", "uint16", "int16", "uint32", "int32",
          "float16", "float32", "float64"]  # fmt: skip
COMPRESSIONS = [None, "lzw", "deflate"]


@pytest.fixture(params=["mojo", "python"], autouse=True)
def backend(request, monkeypatch):
    """Each test runs with the kernels, in chunks that are tiny, and without."""
    if request.param == "mojo":
        if mojo_error is not None:
            pytest.skip(f"needs mojo: {mojo_error}")
    else:
        monkeypatch.setattr(_strips, "read_kernel", lambda: None)
    monkeypatch.setattr(_strips, "_CHUNK", 1000)
    return request.param


def counts(shape, dtype, mean=0.3):
    """Values like those of a movie: mostly 0, so that much of it repeats."""
    return np.random.default_rng(0).poisson(mean, shape).astype(dtype)


def assert_same(array, expected):
    assert array.dtype == expected.dtype
    assert array.dtype.isnative
    np.testing.assert_array_equal(array, expected)


def write(path, data, compression="lzw", rows=4, **options):
    options.setdefault("photometric", "minisblack")
    options.setdefault("metadata", None)
    tifffile.imwrite(path, data, compression=compression, rowsperstrip=rows, **options)
    return path


@pytest.mark.parametrize(
    "byteorder, bigtiff", [("<", False), (">", False), (">", True)]
)
@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_reads_movies(tmp_path, dtype, compression, byteorder, bigtiff):
    data = counts((3, 37, 53), dtype)
    path = tmp_path / "movie.tif"
    options = {"byteorder": byteorder, "bigtiff": bigtiff}
    write(path, data.astype(data.dtype.newbyteorder(byteorder)), compression, **options)
    assert_same(tiffio.read(path), data)
    assert_same(tiffio.read(path, threads=1), data)
    assert_same(tiffio.read(path, dtype="float32"), data.astype("float32"))
    assert_same(tiffio.read(path, dtype="int32"), data.astype("int32"))
    header = tiffio.read_header(path)
    assert (header.shape, header.dtype) == (data.shape, data.dtype)
    assert header.compression == (compression or "none")


@pytest.mark.parametrize("rows", [1, 2, 36, 37, 100])
@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_strips_of_any_size(tmp_path, compression, rows):
    data = counts((3, 37, 53), "uint8")
    path = write(tmp_path / "movie.tif", data, compression, rows)
    assert_same(tiffio.read(path), data)
    assert_same(tiffio.read(path, dtype="float32"), data.astype("float32"))


@pytest.mark.parametrize("byteorder", "<>")
@pytest.mark.parametrize("compression", ["lzw", "deflate"])
@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint32"])
def test_rows_of_differences(tmp_path, dtype, compression, byteorder):
    data = np.random.default_rng(0).integers(0, 255, (3, 37, 53)).astype(dtype)
    stored = data.astype(data.dtype.newbyteorder(byteorder))
    path = tmp_path / "movie.tif"
    write(path, stored, compression, predictor=2, byteorder=byteorder)
    assert_same(tiffio.read(path), data)
    assert_same(tiffio.read(path, dtype="float32"), data.astype("float32"))


def contents():
    """Bytes that the decoders meet in different ways."""
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, 90000, np.uint8)
    return {
        "zeros": np.zeros(90000, np.uint8),
        "noise": noise,  # fills LZW's table, and isn't worth packing
        "sparse": rng.poisson(0.02, 90000).astype(np.uint8),
        "counts": rng.poisson(3, 90000).astype(np.uint8),
        "pairs": np.tile([1, 2], 45000).astype(np.uint8),
        "threes": np.tile([1, 2, 3], 30000).astype(np.uint8),
        "seventeens": np.tile(noise[:17], 5295)[:90000],
        "far": np.tile(noise[:30000], 3),
        # codes of all lengths, up to the longest
        "skewed": np.repeat(
            np.arange(24, dtype=np.uint8), 2 ** np.arange(24) // 200 + 1
        )[rng.permutation(83000)[:80000]].repeat(2)[:90000],
        "few": np.arange(300, dtype=np.uint8).repeat(300),
    }


@pytest.mark.parametrize("compression", ["lzw", 0, 1, 6, 9])
@pytest.mark.parametrize("content", contents())
def test_contents(tmp_path, content, compression):
    """`compression` is LZW, or a level of deflate."""
    data = contents()[content].reshape(300, 300)
    options = {}
    if compression != "lzw":
        options = {"compressionargs": {"level": compression}}
        compression = "deflate"
    for rows in (2, 300):
        path = write(tmp_path / "image.tif", data, compression, rows, **options)
        assert_same(tiffio.read(path), data)


def handmade(strip, compression, shape=(20, 30)):
    """A file of one strip of uint8, packed by the test."""
    tags = [
        (256, shape[1]),
        (257, shape[0]),
        (258, 8),
        (259, compression),
        (262, 1),
        (273, 8),
        (278, shape[0]),
        (279, len(strip)),
    ]
    at = 8 + len(strip)
    entries = b"".join(struct.pack("<HHII", tag, 4, 1, value) for tag, value in tags)
    return (b"II*\0" + struct.pack("<I", at) + strip + struct.pack("<H", len(tags))
            + entries + b"\0" * 4)  # fmt: skip


@pytest.mark.parametrize("strategy", [zlib.Z_FIXED, zlib.Z_HUFFMAN_ONLY, zlib.Z_RLE])
def test_kinds_of_deflate(tmp_path, strategy):
    data = counts((20, 30), "uint8", 30)
    packer = zlib.compressobj(9, zlib.DEFLATED, 15, 9, strategy)
    strip = packer.compress(data[:9].tobytes()) + packer.flush(zlib.Z_FULL_FLUSH)
    strip += packer.compress(data[9:].tobytes()) + packer.flush()
    path = tmp_path / "image.tif"
    path.write_bytes(handmade(strip, 8))
    assert_same(tiffio.read(path), data)
    # a strip may hold more than the image needs, but not less
    for height in (19, 1):
        path.write_bytes(handmade(strip, 8, (height, 30)))
        assert_same(tiffio.read(path), data[:height])
    path.write_bytes(handmade(strip, 8, (21, 30)))
    with pytest.raises(ValueError, match="image 0 is damaged"):
        tiffio.read(path)
    # a checksum that isn't the data's
    path.write_bytes(handmade(strip[:-1] + bytes([strip[-1] ^ 1]), 8))
    with pytest.raises(ValueError, match="image 0 is damaged"):
        tiffio.read(path)


@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_frames(tmp_path, compression):
    data = counts((7, 37, 53), "uint8")
    path = write(tmp_path / "movie.tif", data, compression)
    assert_same(tiffio.read(path, frames=2), data[2])
    assert_same(tiffio.read(path, frames=-1), data[-1])
    assert_same(tiffio.read(path, frames=slice(2, 5)), data[2:5])
    assert_same(tiffio.read(path, frames=slice(2, 3)), data[2:3])
    assert_same(tiffio.read(path, frames=slice(5, 2)), data[5:2])
    with pytest.raises(IndexError):
        tiffio.read(path, frames=7)
    with pytest.raises(ValueError, match="consecutive"):
        tiffio.read(path, frames=slice(None, None, 2))


def test_a_single_image(tmp_path):
    data = counts((37, 53), "float32")
    path = write(tmp_path / "gain.tif", data, rows=37)
    assert_same(tiffio.read(path), data)
    assert_same(tiffio.read(path, frames=0), data)
    assert_same(tiffio.read(path, frames=slice(None)), data[None])
    assert tiffio.read_header(path).shape == (37, 53)


def test_header(tmp_path):
    data = counts((2, 37, 53), "uint8")
    path = tmp_path / "movie.tif"
    orientation = [(274, "H", 1, 4, True)]
    write(path, data, resolution=(2e8, 1e8), resolutionunit="CENTIMETER",
          description="SerialEMCCD", extratags=orientation)  # fmt: skip
    header = tiffio.read_header(path)
    assert header.pixel_size == pytest.approx((1, 0.5))  # y, x
    assert header.orientation == 4
    assert header.description == "SerialEMCCD"
    write(path, data, resolution=(1e8, 1e8), resolutionunit="INCH")
    assert tiffio.read_header(path).pixel_size == pytest.approx((2.54, 2.54))
    assert tiffio.read_header(path).orientation == 1
    for unit, resolution in [("INCH", 72), ("NONE", 1e8)]:
        write(path, data, resolution=(resolution,) * 2, resolutionunit=unit)
        assert tiffio.read_header(path).pixel_size is None
    write(path, data)
    assert tiffio.read_header(path).pixel_size is None


def test_thumbnails_are_left_out(tmp_path):
    data = counts((2, 37, 53), "uint8")
    path = tmp_path / "movie.tif"
    with tifffile.TiffWriter(path) as tif:
        tif.write(data[0], photometric="minisblack", metadata=None)
        tif.write(data[0, :5, :5], subfiletype=1, metadata=None)
        tif.write(data[1], photometric="minisblack", metadata=None)
    assert_same(tiffio.read(path), data)


@pytest.mark.parametrize(
    "shape, options, message",
    [
        ((32, 32), {"tile": (16, 16)}, "tiles"),
        ((8, 8, 3), {"photometric": "rgb"}, "several values per pixel"),
        ((8, 8), {"compression": "zstd"}, "compressed by method 50000"),
        ((8, 8), {"dtype": "uint64"}, "64 bits"),
        ((8, 8), {"compression": "lzw", "predictor": 3}, "predictor 3"),
        ((3, 8, 8), {"metadata": {}, "imagej": True}, "only the first"),
    ],
)
def test_what_is_refused(tmp_path, shape, options, message):
    path = tmp_path / "file.tif"
    options = {"photometric": "minisblack", "dtype": "float32", **options}
    options.setdefault("metadata", None)
    data = np.zeros(shape, options.pop("dtype"))
    if options.get("imagej"):
        data = data.astype("uint8")
        tifffile.imwrite(path, data[:1], description="ImageJ=1\nimages=3\n",
                         metadata=None, photometric="minisblack")  # fmt: skip
    else:
        tifffile.imwrite(path, data, **options)
    with pytest.raises(ValueError, match=f"file.tif: .*{message}"):
        tiffio.read(path)


def test_images_that_are_not_alike(tmp_path):
    path = tmp_path / "file.tif"
    with tifffile.TiffWriter(path) as tif:
        tif.write(np.zeros((8, 8), "uint8"), metadata=None)
        tif.write(np.zeros((8, 9), "uint8"), metadata=None)
    with pytest.raises(ValueError, match="image 1 differs"):
        tiffio.read(path)


def test_files_that_are_not_tiff(tmp_path):
    path = tmp_path / "file.tif"
    for raw, message in [(b"", "empty"), (b"II", "not a TIFF"), (b"text" * 9, "not a")]:
        path.write_bytes(raw)
        with pytest.raises(ValueError, match=message):
            tiffio.read_header(path)


@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_damaged_files(tmp_path, compression):
    """Whatever is cut off or changed, there is an error or an array, not a crash."""
    path = tmp_path / "file.tif"
    data = counts((2, 9, 31), "uint8", 2)
    whole = write(path, data, compression).read_bytes()
    for size in range(0, len(whole), 11):
        path.write_bytes(whole[:size])
        try:
            assert_same(tiffio.read(path), data)  # all but the padding at the end
            assert size > len(whole) - 32
        except ValueError as error:
            assert "file.tif: " in str(error)
    rng = np.random.default_rng(0)
    for _ in range(400):
        damaged = bytearray(whole)
        for _ in range(rng.integers(1, 4)):
            damaged[rng.integers(len(whole))] = rng.integers(256)
        path.write_bytes(damaged)
        try:
            tiffio.read(path)
        except ValueError as error:
            assert "file.tif: " in str(error)


@pytest.mark.parametrize("compression", ["lzw", "deflate"])
def test_damaged_strips(tmp_path, compression):
    """The decoders stay within their memory whatever they are given."""
    path = tmp_path / "file.tif"
    rng = np.random.default_rng(0)
    data = rng.poisson(2, (60, 70)).astype("uint8")
    write(path, data, compression, rows=60)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        start, size = page.dataoffsets[0], page.databytecounts[0]
    strip = path.read_bytes()[start : start + size]
    method = 5 if compression == "lzw" else 8
    n_read = 0
    for i in range(600):
        if i % 3 == 0:  # nothing but noise, after a start that is right
            changed = strip[:2] + rng.integers(0, 256, 300, np.uint8).tobytes()
        else:
            changed = bytearray(strip)
            for _ in range(rng.integers(1, 5)):
                changed[rng.integers(2, size)] = rng.integers(256)
        path.write_bytes(handmade(bytes(changed), method, (60, 70)))
        try:
            n_read += tiffio.read(path).shape == (60, 70)
        except ValueError as error:
            assert "image 0 is damaged" in str(error)
    if compression == "deflate":
        assert n_read <= 2  # by its checksum
