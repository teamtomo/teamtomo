"""A GPU renders the same images as the CPU. Without one, the calls still compile."""

from std.os.path import join
from std.sys import has_accelerator
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_raises

from max.gpu.host import DeviceContext

from helpers import N_FRAMES, assert_shows, random_frames, write_frames
from eerfile import EERFile


def test_gpu_shows_the_events() raises:
    comptime if has_accelerator():
        var frames = random_frames(N_FRAMES, 20)
        var ctx = DeviceContext()
        with TemporaryDirectory() as directory:
            var path = join(directory, "movie.eer")
            write_frames(path, frames)
            for in_memory in [False, True]:
                var movie = EERFile(path, in_memory=in_memory)
                for factor in [1, 2, 4]:
                    assert_shows(
                        movie.render(
                            ctx,
                            4,
                            super_resolution=factor,
                            drop_incomplete=False,
                        ).to_host(),
                        frames,
                        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10]],
                        factor,
                    )
                var groups: List[List[Int]] = [[10, 0, 3], List[Int](), [3]]
                assert_shows(
                    movie.render[DType.int32](ctx, groups).to_host(),
                    frames,
                    groups,
                    1,
                )
                var nothing: List[List[Int]] = [List[Int]()]
                assert_shows(
                    movie.render(ctx, nothing).to_host(), frames, nothing, 1
                )


def test_gpu_calls_compile_without_a_gpu() raises:
    comptime if not has_accelerator():
        with TemporaryDirectory() as directory:
            var path = join(directory, "movie.eer")
            write_frames(path, random_frames(N_FRAMES, 20))
            var movie = EERFile(path)
            with assert_raises():
                _ = movie.render(DeviceContext(), 4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
