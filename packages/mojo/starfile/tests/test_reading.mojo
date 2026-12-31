"""What the text of a STAR file is read as."""

from std.math import isinf, isnan
from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from starfile import StarFile

comptime PARTICLES = """# version 30001

data_optics

_rlnOpticsGroupName   "group 1"   # a name
_rlnVoltage           300
_rlnPixelSize         1.35

  data_particles

loop_
_rlnCoordinateX #1
_rlnClassNumber #2
_rlnMicrographName #3
_rlnDefocusU #4

# the rows
  10.5  1  a/b.mrc    1.0e4
-3      2  'two words'  nan

7       3  x  12 #not this
        """


def test_blocks_and_values() raises:
    var star = StarFile.parse(PARTICLES)
    assert_equal(star.block_names(), ["optics", "particles"])
    assert_true("optics" in star and "nothing" not in star)

    ref optics = star["optics"]
    assert_false(optics.is_loop)
    assert_equal(optics.string("rlnOpticsGroupName"), "group 1")
    assert_equal(optics.int("rlnVoltage"), 300)
    assert_equal(optics.float("rlnVoltage"), 300.0)
    assert_equal(optics.float("rlnPixelSize"), 1.35)

    ref particles = star["particles"]
    assert_true(particles.is_loop)
    assert_equal(particles.n_rows(), 3)
    assert_equal(particles.floats("rlnCoordinateX"), [10.5, -3, 7])
    assert_equal(particles.ints("rlnClassNumber"), [1, 2, 3])
    assert_equal(particles.floats("rlnClassNumber"), [1, 2, 3])
    assert_equal(
        particles.strings("rlnMicrographName"), ["a/b.mrc", "two words", "x"]
    )
    var defocus = particles.floats("rlnDefocusU")
    assert_equal(defocus[0], 1e4)
    assert_true(isnan(defocus[1]))


def _kind(values: String) raises -> String:
    var star = StarFile.parse(String("data_\nloop_\n_v #1\n", values, "\n"))
    return star[""]["v"].kind()


def test_types_of_columns() raises:
    assert_equal(_kind("1\n+2\n-3"), "int")
    assert_equal(_kind("1\n2.\n-.5e-3"), "float")
    assert_equal(_kind("1\nnan\n<NA>\n''"), "float")
    assert_equal(_kind("1\nInfinity\n-inf"), "float")
    assert_equal(_kind("1\n12345678901234567890"), "float")
    assert_equal(_kind("1\nimg.mrc"), "string")
    assert_equal(_kind("''\n''"), "string")
    assert_equal(_kind("True\nFalse"), "string")
    assert_equal(_kind("1e\n2"), "string")
    var values = StarFile.parse("data_\nloop_\n_v #1\n-INF\n0.1\n")[""].floats(
        "v"
    )
    assert_true(isinf(values[0]) and values[0] < 0)
    assert_equal(values[1], 0.1)


def test_columns_kept_as_text() raises:
    var star = StarFile.parse(
        "data_a\n_id 007\n_n 1\n\ndata_b\nloop_\n_id #1\n_n #2\n001 1\n002 2",
        as_strings=["id"],
    )
    assert_equal(star["a"].string("id"), "007")
    assert_equal(star["b"].strings("id"), ["001", "002"])
    assert_equal(star["b"].ints("n"), [1, 2])


def test_blocks_without_rows() raises:
    var star = StarFile.parse("data_a\n\ndata_b\nloop_\n_x #1\n_y #2\n\n")
    assert_equal(len(star["a"].columns), 0)
    assert_equal(star["b"].column_names(), ["x", "y"])
    assert_equal(star["b"].n_rows(), 0)
    # of any type
    assert_equal(len(star["b"].ints("x")), 0)
    assert_equal(len(star["b"].strings("x")), 0)


def test_many_rows_on_several_threads() raises:
    comptime N = 70_000  # more than one chunk of rows, and of bytes
    var text = String("data_\r\nloop_\r\n_i #1\r\n_x #2\r\n_s #3\r\n")
    for i in range(N):
        text.write(i, "\t", i, ".25  micrographs/image_", i, ".mrc\r\n")
    for threads in [1, 4]:
        ref block = StarFile.parse(text, threads=threads).blocks[0]
        var i = block.ints("i")
        var x = block.floats("x")
        var s = block.strings("s")
        assert_equal(block.n_rows(), N)
        var n_wrong = 0
        for r in range(N):
            n_wrong += Int(
                Int(i[r]) != r
                or x[r] != Float64(r) + 0.25
                or s[r] != String("micrographs/image_", r, ".mrc")
            )
        assert_equal(n_wrong, 0)


def test_errors_say_what_is_wrong() raises:
    with assert_raises(contains="line 6, in block data_b, does not have 2"):
        _ = StarFile.parse("data_b\nloop_\n_x #1\n_y #2\n1 2\n3\n4 5\n")
    with assert_raises(contains="line 2, in block data_b, does not have 2"):
        _ = StarFile.parse("data_b\n_x 1 2\n")
    var star = StarFile.parse("data_b\nloop_\n_x #1\n_y #2\n1 a\n3 b\n")
    with assert_raises(contains="there is no block data_c"):
        _ = star["c"].n_rows()
    with assert_raises(contains="has no column z"):
        _ = star["b"].ints("z")
    with assert_raises(contains="column y holds string values"):
        _ = star["b"].floats("y")
    with assert_raises(contains="as_strings"):
        _ = star["b"].strings("x")
    with assert_raises(contains="has 2 rows, not one"):
        _ = star["b"].int("x")
    with assert_raises(contains="threads must be at least 1"):
        _ = StarFile.parse("data_\n", threads=0)
    with TemporaryDirectory() as directory:
        var path = join(directory, "file.star")
        with open(path, "w") as file:
            file.write("not a STAR file\n")
        with assert_raises(contains="has no data blocks"):
            _ = StarFile(path)
        with assert_raises():
            _ = StarFile(join(directory, "missing.star"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
