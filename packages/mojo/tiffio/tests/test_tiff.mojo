"""The files in `examples` are read to what is in them, and damaged ones refused.

Run from the directory of the package, or of its conda test.
"""

from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from tiffio import TIFFFile, write_tiff


def check(path: String, dtype: DType, compression: Int) raises:
    var movie = TIFFFile(path)
    assert_equal(movie.header.n_images, 3)
    assert_equal(movie.header.height, 20)
    assert_equal(movie.header.width, 30)
    assert_equal(movie.header.dtype, dtype)
    assert_equal(movie.header.compression, compression)
    assert_almost_equal(movie.header.pixel_size.value()[1], 1.25, atol=1e-6)
    for threads in [1, 4]:
        var frames = movie.read(threads=threads)
        assert_equal(len(frames), 3)
        for i in range(3 * 20 * 30):
            assert_equal(frames.data[i], Float32((i * i) // 97 % 7))
    var last = movie.read(2)
    assert_equal(len(last), 1)
    for i in range(20 * 30):
        var j = 2 * 20 * 30 + i
        assert_equal(last.image(0)[i], Float32((j * j) // 97 % 7))


def test_lzw() raises:
    check("examples/tiny.tif", DType.uint8, 5)


def test_big_endian_deflate_of_differences() raises:
    check("examples/tiny_deflate.tif", DType.int16, 32946)


def test_written_files_are_read() raises:
    var frames = TIFFFile("examples/tiny.tif").read[DType.uint8]()
    with TemporaryDirectory() as directory:
        var path = join(directory, "written.tif")
        for compression in ["lzw", "deflate", "none"]:
            write_tiff(path, frames, compression=compression, pixel_size=1.25)
            var number = 5 if compression == "lzw" else (
                8 if compression == "deflate" else 1
            )
            check(path, DType.uint8, number)
        with assert_raises(contains="compression is"):
            write_tiff(path, frames, compression="zip")


def test_what_is_refused() raises:
    var movie = TIFFFile("examples/tiny.tif")
    assert_equal(len(movie.read[DType.uint8]().data), 3 * 20 * 30)
    with assert_raises(contains="holds uint8, not int16"):
        _ = movie.read[DType.int16]()
    with assert_raises(contains="which has 3"):
        _ = movie.read(2, 4)
    with TemporaryDirectory() as directory:
        var path = join(directory, "short.tif")
        with open("examples/tiny.tif", "r") as file:
            var start = file.read_bytes(600)
            with open(path, "w") as short:
                short.write_all(start)
        with assert_raises(contains="short.tif: "):
            _ = TIFFFile(path).read()
        with open(path, "w") as file:
            file.write("this is not a TIFF file")
        with assert_raises(contains="not a TIFF file"):
            _ = TIFFFile(path)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
