"""The files in `examples` are read to what is in them, and damaged ones refused.

Run from the directory of the package, or of its conda test.
"""

from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from dmfile import DMFile


def check(path: String, version: Int) raises:
    var dm = DMFile(path)
    assert_equal(dm.version, version)
    assert_equal(len(dm.images), 2)
    assert_true(dm.images[0].is_thumbnail)
    assert_false(dm.images[1].is_thumbnail)
    ref image = dm.image()
    assert_equal(image.name, "Gain Reference")
    assert_equal(image.dtype(), DType.float32)
    assert_equal(image.shape[0], 6)
    assert_equal(image.shape[1], 8)
    assert_almost_equal(image.pixel_size[1], 0.1, atol=1e-6)
    assert_equal(image.units[1], "nm")
    assert_equal(dm.tags.float("ImageList.1.ImageTags.Voltage"), 300000)
    for threads in [1, 4]:
        var gain = dm.read(threads=threads)
        assert_equal(len(gain), 1)
        for row in range(6):
            for column in range(8):
                var expected = 1 + Float32(row * 8 + column) / 64
                assert_equal(gain[0, row, column], expected)


def test_dm4() raises:
    check("examples/tiny.dm4", 4)


def test_big_endian_dm3() raises:
    check("examples/tiny.dm3", 3)


def test_what_is_refused() raises:
    var dm = DMFile("examples/tiny.dm4")
    with assert_raises(contains="holds float32, not int16"):
        _ = dm.read[DType.int16]()
    with assert_raises(contains="type 23"):
        _ = dm.read(0)
    with assert_raises(contains="no image 2"):
        _ = dm.read(2)
    with assert_raises(contains="there is no tag"):
        _ = dm.tags.int("Missing")
    with assert_raises(contains="is not text"):
        _ = dm.tags.string("ImageList.1.ImageTags.Voltage")
    with TemporaryDirectory() as directory:
        var path = join(directory, "short.dm4")
        with open("examples/tiny.dm4", "r") as file:
            var start = file.read_bytes(800)
            with open(path, "w") as short:
                short.write_all(start)
        with assert_raises(contains="ends before its data does"):
            _ = DMFile(path)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
