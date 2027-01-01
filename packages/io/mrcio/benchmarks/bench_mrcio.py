"""Benchmark: mrcio against mrcfile, on files in the page cache.

    python packages/io/mrcio/benchmarks/bench_mrcio.py [directory] [--mb 512]

Writes a file of each type to the directory (by default, a temporary one), and
prints the best of some runs, in milliseconds, of reading it, reading it as
float32, and writing it. A temporary directory in memory (``/dev/shm``) leaves out
the disk, which writing otherwise mostly waits for.
"""

import argparse
import pathlib
import tempfile
import time
import warnings
from unittest import mock

import mrcfile
import numpy as np

import mrcio
from mrcio import _arrays, _write

DTYPES = ("int8", "int16", "float16", "float32")


def best(function, repeats):
    """The shortest time of some runs, in milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


def main():
    """Time each task on a file of each type."""
    warnings.simplefilter("ignore", DeprecationWarning)  # numpy's, of mrcfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?")
    parser.add_argument("--dtypes", nargs="+", default=DTYPES)
    parser.add_argument("--mb", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    without_mojo = (
        mock.patch.object(_arrays, "read_kernel", lambda: None),
        mock.patch.object(_write, "write_kernel", lambda: None),
    )
    print(f"{args.mb} MB, ms".ljust(26), "mrcfile   mrcio  mrcio without Mojo")
    with tempfile.TemporaryDirectory(dir=args.directory) as directory:
        path = pathlib.Path(directory, "file.mrc")
        for dtype in args.dtypes:
            size = np.dtype(dtype).itemsize
            section = np.random.default_rng(0).normal(20, 9, (1024, 1024))
            data = np.broadcast_to(section, (args.mb // size, 1024, 1024))
            data = data.astype(dtype, order="C")
            mrcio.write(path, data, overwrite=True)  # and load the kernels
            mrcio.read(path, dtype="float32")
            tasks = {
                "read": (lambda: mrcfile.read(path), lambda: mrcio.read(path)),
                "read as float32": (
                    lambda: mrcfile.read(path).astype("float32"),
                    lambda: mrcio.read(path, dtype="float32"),
                ),
                "write": (
                    lambda data=data: mrcfile.write(path, data, overwrite=True),
                    lambda data=data: mrcio.write(path, data, overwrite=True),
                ),
            }
            for task, (theirs, ours) in tasks.items():
                numbers = [best(theirs, args.repeats), best(ours, args.repeats)]
                with without_mojo[0], without_mojo[1]:
                    numbers.append(best(ours, args.repeats))
                print(
                    f"{dtype} {task}".ljust(26), *(f"{n:7.0f}" for n in numbers),
                    flush=True,
                )  # fmt: skip


if __name__ == "__main__":
    main()
