"""Files are read to what was written into them."""

from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mrcio import MRCArray, MRCFile, write_mrc

comptime SECTIONS = 5
comptime HEIGHT = 700
comptime WIDTH = 613


def ramp[dtype: DType]() raises -> MRCArray[dtype]:
    var values = List[Scalar[dtype]](capacity=SECTIONS * HEIGHT * WIDTH)
    for i in range(SECTIONS * HEIGHT * WIDTH):
        values.append(Scalar[dtype](i % 113))
    return MRCArray(values^, SECTIONS, HEIGHT, WIDTH)


def check_round_trip[dtype: DType](directory: String) raises:
    var array = ramp[dtype]()
    var path = join(directory, "file.mrc")
    write_mrc(path, array, pixel_size=1.5)
    var mrc = MRCFile(path)
    assert_equal(mrc.header.dtype(), dtype)
    assert_equal(mrc.header.n_sections, SECTIONS)
    assert_equal(mrc.header.height, HEIGHT)
    assert_equal(mrc.header.width, WIDTH)
    assert_equal(mrc.header.pixel_size[0], 1.5)
    assert_equal(mrc.header.pixel_size[2], 1.5)
    assert_equal(mrc.header.space_group, 1)
    assert_equal(mrc.header.labels[0], "Written by mrcio")
    assert_equal(mrc.header.minimum, 0)
    assert_equal(mrc.header.maximum, 112)
    assert_almost_equal(mrc.header.mean, 56, atol=0.01)
    assert_almost_equal(mrc.header.rms, 32.62, atol=0.01)
    var read = mrc.read[dtype]()
    var floats = mrc.read()
    var some = mrc.read(2, 4, threads=1)
    assert_equal(len(floats), SECTIONS)
    assert_equal(len(some), 2)
    for i in range(len(array.data)):
        if read.data[i] != array.data[i]:
            raise Error("value ", i, " is ", read.data[i])
        if floats.data[i] != array.data[i].cast[DType.float32]():
            raise Error("value ", i, " is ", floats.data[i], " as float32")
    assert_equal(some[1, 20, 30], floats[3, 20, 30])
    assert_equal(some.section(0)[7], floats[2, 0, 7])


def test_every_dtype() raises:
    with TemporaryDirectory() as directory:
        check_round_trip[DType.int8](directory)
        check_round_trip[DType.int16](directory)
        check_round_trip[DType.uint16](directory)
        check_round_trip[DType.float16](directory)
        check_round_trip[DType.float32](directory)


def test_stacks_of_images() raises:
    with TemporaryDirectory() as directory:
        var path = join(directory, "file.mrc")
        write_mrc(path, ramp[DType.int8](), image_stack=True)
        var header = MRCFile(path).header.copy()
        assert_equal(header.space_group, 0)
        assert_equal(header.sections_per_volume, 1)


def test_what_is_refused() raises:
    with TemporaryDirectory() as directory:
        var path = join(directory, "file.mrc")
        write_mrc(path, ramp[DType.int8]())
        var mrc = MRCFile(path)
        with assert_raises(contains="holds int8, not int16"):
            _ = mrc.read[DType.int16]()
        with assert_raises(contains="which has 5"):
            _ = mrc.read(3, 6)
        with open(path, "r") as file:
            var start = file.read_bytes(3000)
            with open(path, "w") as short:
                short.write_all(start)
        with assert_raises(contains="ends before its data does"):
            _ = mrc.read()
        with open(path, "w") as file:
            file.write("not an MRC file")
        with assert_raises(contains="not an MRC file"):
            _ = MRCFile(path)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
