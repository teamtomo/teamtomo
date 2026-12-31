"""Files that are written are read back as they were."""

from std.math import isinf, isnan
from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from starfile import DataBlock, StarFile


def test_round_trip() raises:
    var optics = DataBlock("optics", is_loop=False)
    optics.add_int("rlnVoltage", 300)
    optics.add_float("rlnPixelSize", 1.35)
    optics.add_string("rlnName", "group 1")

    comptime N = 10_000  # more than one chunk
    var ints = List[Int64](capacity=N)
    var floats = List[Float64](capacity=N)
    var texts = List[String](capacity=N)
    for i in range(N):
        ints.append(Int64(i) - 5000)
        floats.append(1.0 / Float64(i + 1) * 10.0 ** Float64(i % 40 - 20))
        texts.append(String("image ", i))
    var special: List[String] = [
        "",
        "a#b",
        "'a",
        '"a',
        'it"s',
        'say "a b"',
        "ü",
    ]
    for i in range(len(special)):
        texts[i] = special[i]
    floats[0] = FloatLiteral.nan
    floats[1] = FloatLiteral.negative_infinity
    floats[2] = 5.0  # must not come back as an integer
    var particles = DataBlock("particles")
    particles.add_ints("rlnClassNumber", ints.copy())
    particles.add_floats("rlnDefocusU", floats.copy())
    particles.add_strings("rlnMicrographName", texts.copy())

    var star = StarFile()
    star.add(optics^)
    star.add(particles^)
    with TemporaryDirectory() as directory:
        var path = join(directory, "file.star")
        star.write(path)
        var again = StarFile(path)
        assert_equal(again.block_names(), ["optics", "particles"])
        assert_equal(again["optics"].int("rlnVoltage"), 300)
        assert_equal(again["optics"].float("rlnPixelSize"), 1.35)
        assert_equal(again["optics"].string("rlnName"), "group 1")
        ref block = again["particles"]
        assert_equal(block.ints("rlnClassNumber"), ints)
        assert_equal(block.strings("rlnMicrographName"), texts)
        var values = block.floats("rlnDefocusU")
        assert_true(isnan(values[0]))
        assert_true(isinf(values[1]) and values[1] < 0)
        for i in range(2, N):
            assert_equal(values[i], floats[i])


def test_changes_in_place() raises:
    var star = StarFile.parse("data_b\nloop_\n_x #1\n1.5\n2.5\n")
    star["b"]["x"].values[List[Float64]][1] = 7.5
    star["b"].add_strings("name", ["a", "b"])
    star["b"].add_strings("name", ["c", "d"])
    var again = StarFile.parse(star.to_string())
    assert_equal(again["b"].column_names(), ["x", "name"])
    assert_equal(again["b"].floats("x"), [1.5, 7.5])
    assert_equal(again["b"].strings("name"), ["c", "d"])


def test_what_a_file_can_not_hold() raises:
    var block = DataBlock("b")
    block.add_ints("x", [1, 2])
    with assert_raises(contains="has 1 rows, and block data_b has 2"):
        block.add_float("y", 1.5)
    var pairs = DataBlock("p", is_loop=False)
    with assert_raises(contains="isn't a loop"):
        pairs.add_ints("x", [1, 2])

    for text in ["two\nlines", "both \" and '"]:
        var star = StarFile()
        var bad = DataBlock("b", is_loop=False)
        bad.add_string("x", text)
        star.add(bad^)
        with assert_raises(contains="can't hold"):
            _ = star.to_string()
    var star = StarFile()
    var bad = DataBlock("b", is_loop=False)
    bad.add_float("a name", 1.5)
    star.add(bad^)
    with assert_raises(contains="can't be named"):
        _ = star.to_string()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
