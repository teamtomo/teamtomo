"""Benchmark: tiffio against tifffile (with imagecodecs).

    python packages/io/tiffio/benchmarks/bench_tiffio.py movie.tif gain.tif ... [-n 8]

Prints the best of some runs, in milliseconds, of reading the first images of each
file from the page cache, and checks that both agree. tifffile is timed with one
thread, 4 and as many as it chooses, of which the best is given: more are often
slower. With --write, times writing them with 16 threads, to memory.
"""

import argparse
import pathlib
import tempfile
import time

import numpy as np
import tifffile

import tiffio


def best(function, repeats=3):
    """The shortest time of some runs, in milliseconds, and the result."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3, result


def time_writing(paths, n):
    """Time writing the first images of each file to memory (/dev/shm)."""
    print("tifffile  size  tiffio  size")
    for path in paths:
        images = tiffio.read(path)
        images = images[:n] if images.ndim == 3 else images
        for compression in ("lzw", "deflate"):
            with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
                out = pathlib.Path(directory, "out.tif")
                options = {"compression": compression, "photometric": "minisblack"}
                theirs, _ = best(
                    lambda p=out, i=images, o=options: tifffile.imwrite(
                        p, i, maxworkers=16, metadata=None, **o
                    )
                )
                their_size = out.stat().st_size / images.nbytes
                ours, _ = best(
                    lambda p=out, i=images, c=compression: tiffio.write(
                        p, i, compression=c, overwrite=True
                    )
                )
                size = out.stat().st_size / images.nbytes
                if not np.array_equal(tifffile.imread(out), images):
                    raise ValueError(f"{path}: tifffile reads something else")
            print(f"{theirs:8.0f} {their_size:5.0%} {ours:7.0f} {size:5.0%}",
                  f"  {images.shape} {images.dtype} {compression}",
                  flush=True)  # fmt: skip


def main():
    """Time both readers on each file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("-n", type=int, default=8, help="images to read of a movie")
    parser.add_argument("--write", action="store_true", help="time writing instead")
    args = parser.parse_args()
    if args.write:
        time_writing(args.paths, args.n)
        return
    print("tifffile (threads)  tiffio: 1 thread  4 threads  default  as float32")
    for path in args.paths:
        header = tiffio.read_header(path)
        n = min(args.n, header.shape[0]) if len(header.shape) == 3 else 1
        frames = slice(0, n)
        tiffio.read(path, frames=0)  # load the kernels, and the file
        theirs = {}
        for threads in (1, 4, None):
            theirs[threads], expected = best(
                lambda p=path, n=n, t=threads: tifffile.imread(
                    p, key=range(n), maxworkers=t
                ),
                1 if threads == 1 else 2,
            )
        ours = []
        for options in ({"threads": 1}, {"threads": 4}, {}, {"dtype": "float32"}):
            ms, images = best(
                lambda p=path, f=frames, o=options: tiffio.read(p, frames=f, **o)
            )
            if not np.array_equal(images, expected.reshape(images.shape)):
                raise ValueError(f"{path}: tifffile reads something else")
            ours.append(ms)
        fastest = min(theirs, key=theirs.get)
        print(f"{theirs[fastest]:8.0f} ({fastest})", *(f"{ms:13.0f}" for ms in ours),
              f"  {n} x {header.shape[-2:]} {header.dtype} {header.compression}",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
