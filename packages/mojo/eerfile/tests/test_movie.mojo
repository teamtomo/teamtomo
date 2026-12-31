"""Movies are read and rendered to exactly the events written into them."""

from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
)

from helpers import (
    HEIGHT,
    N_FRAMES,
    WIDTH,
    assert_shows,
    encode,
    random_frames,
    write_frames,
    write_movie,
)
from eerfile import EERFile, EERHeader

comptime PAIRS: List[List[Int]] = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]


def test_consecutive_frames_are_summed() raises:
    var frames = random_frames(N_FRAMES, 20)
    with TemporaryDirectory() as directory:
        var path = join(directory, "movie.eer")
        write_frames(path, frames)
        for in_memory in [False, True]:
            var movie = EERFile(path, in_memory=in_memory)
            assert_equal(movie.n_frames(), N_FRAMES)
            assert_equal(movie.height(), HEIGHT)
            assert_equal(movie.width(), WIDTH)
            assert_equal(movie.orientation(), 2)
            assert_equal(movie.max_super_resolution(), 4)
            for factor in [1, 2, 4]:
                assert_shows(
                    movie.render(2, super_resolution=factor),
                    frames,
                    materialize[PAIRS](),
                    factor,
                )


def test_every_dtype_and_event_density() raises:
    with TemporaryDirectory() as directory:
        var path = join(directory, "movie.eer")
        for one_in in [1, 3, 5000]:
            var frames = random_frames(N_FRAMES, one_in)
            write_frames(path, frames)
            var movie = EERFile(path)
            var pairs = materialize[PAIRS]()
            assert_shows(movie.render[DType.uint8](2), frames, pairs, 1)
            assert_shows(movie.render[DType.int16](2), frames, pairs, 1)
            assert_shows(movie.render[DType.uint16](2), frames, pairs, 1)
            assert_shows(movie.render[DType.int32](2), frames, pairs, 1)
            assert_shows(movie.render(2, threads=1), frames, pairs, 1)
            var counts = movie.event_counts()
            for i in range(N_FRAMES):
                assert_equal(counts[i], len(frames[i]))


def test_ranges_and_groups_of_frames() raises:
    var frames = random_frames(N_FRAMES, 20)
    with TemporaryDirectory() as directory:
        var path = join(directory, "movie.eer")
        write_frames(path, frames)
        for in_memory in [False, True]:
            var movie = EERFile(path, in_memory=in_memory)
            assert_shows(
                movie.render(3, start=2, stop=9),
                frames,
                [[2, 3, 4], [5, 6, 7]],
                1,
            )
            assert_shows(
                movie.render(3, start=5, drop_incomplete=False),
                frames,
                [[5, 6, 7], [8, 9, 10]],
                1,
            )
            assert_shows(
                movie.render(4, start=5, drop_incomplete=False),
                frames,
                [[5, 6, 7, 8], [9, 10]],
                1,
            )
            var empty = List[Int]()
            var groups: List[List[Int]] = [[10, 0, 3], empty^, [3]]
            assert_shows(movie.render(groups), frames, groups, 1)
            var nothing: List[List[Int]] = [List[Int]()]
            assert_shows(movie.render(nothing), frames, nothing, 1)


def test_classic_and_big_endian_files_and_metadata() raises:
    var frames = random_frames(2, 20)
    var streams = List[List[UInt8]]()
    for events in frames:
        streams.append(encode(events, HEIGHT * WIDTH))
    var xml = String(
        '<metadata><item name="exposureTime" unit="s">1.5</item>',
        '<item name="totalDose" unit="e/pixel">8</item>',
        '<item name="sensorPixelSize.height" unit="m">1e-10</item>',
        '<item name="sensorPixelSize.width" unit="m">2e-10</item>',
        '<item name="cameraName">A &amp; B</item></metadata>',
    )
    with TemporaryDirectory() as directory:
        var path = join(directory, "movie.eer")
        for big_tiff in [False, True]:
            for big_endian in [False, True]:
                write_movie(
                    path,
                    streams,
                    big_tiff=big_tiff,
                    big_endian=big_endian,
                    metadata=xml,
                )
                var movie = EERFile(path)
                assert_shows(movie.render(1), frames, [[0], [1]], 1)
                ref header = movie.header
                assert_equal(header.metadata["cameraName"], "A & B")
                assert_equal(header.units["exposureTime"], "s")
                assert_equal(header.exposure_time().value(), 1.5)
                assert_almost_equal(header.pixel_width().value(), 2)
                assert_almost_equal(header.total_dose().value(), 4)
                assert_false(header.dose_rate_per_pixel())


def test_malformed_metadata_is_skipped() raises:
    var header = EERHeader(
        [
            '<metadata><item name="a"</item>x><item name="b</item><item',
            '<metadata><item>1</item><item name="c">2</item></metadata>',
        ]
    )
    assert_equal(len(header.metadata), 1)
    assert_equal(header.metadata["c"], "2")


def test_errors_say_what_is_wrong() raises:
    var frames = random_frames(3, 20)
    with TemporaryDirectory() as directory:
        var path = join(directory, "movie.eer")
        write_frames(path, frames)
        var movie = EERFile(path)
        with assert_raises(contains="must be 1, 2 or 4, not 3"):
            _ = movie.render(1, super_resolution=3)
        with assert_raises(contains="finer than the events"):
            _ = movie.render(1, super_resolution=8)
        with assert_raises(contains="frames_per_group must be at least 1"):
            _ = movie.render(0)
        with assert_raises(contains="which has 3"):
            _ = movie.render(1, stop=4)
        with assert_raises(contains="frame -1 is not in"):
            _ = movie.render([[-1]])
        with assert_raises(contains="threads must be at least 1"):
            _ = movie.render(1, threads=0)

        # its last run passes the end of the frame
        var good = encode(frames[0], HEIGHT * WIDTH)
        var corrupt = encode(frames[0], HEIGHT * WIDTH + 1)
        write_movie(path, [good.copy(), corrupt^])
        with assert_raises(contains="1 frame(s) of"):
            _ = EERFile(path).render(1)

        var bytes: List[UInt8]
        with open(path, "r") as file:
            bytes = file.read_bytes()
        for size in [0, 10, 20, len(bytes) - 1]:
            with open(path, "w") as file:
                file.write_bytes(Span(bytes)[:size])
            with assert_raises():
                _ = EERFile(path)
        with open(path, "w") as file:
            file.write("this is a text file, not a movie")
        with assert_raises(contains="is not a TIFF file"):
            _ = EERFile(path)
        with assert_raises():
            _ = EERFile(join(directory, "missing.eer"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
