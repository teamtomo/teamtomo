"""Benchmark: dmfile against ncempy (`pip install ncempy`).

    python packages/io/dmfile/benchmarks/bench_dmfile.py gain.dm4 ...

Prints the best of 5 runs, in milliseconds, of reading the image of each file from
the page cache, as it is stored and as float32, and checks that both agree.
"""

import sys
import time

import numpy as np
from ncempy.io import dm

import dmfile


def best(function):
    """The shortest time of 5 runs, in milliseconds, and the result."""
    times = []
    for _ in range(5):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3, result


def main():
    """Time both readers on each file."""
    print("ncempy  dmfile | as float32: ncempy  dmfile")
    for path in sys.argv[1:]:
        dmfile.read(path, dtype="float32")  # load the kernels
        theirs, expected = best(lambda path=path: dm.dmReader(path)["data"])
        ours, image = best(lambda path=path: dmfile.read(path))
        np.testing.assert_array_equal(image, expected)
        theirs_f, _ = best(lambda p=path: dm.dmReader(p)["data"].astype("float32"))
        ours_f, _ = best(lambda path=path: dmfile.read(path, dtype="float32"))
        print(f"{theirs:6.0f} {ours:7.0f} | {theirs_f:18.0f} {ours_f:7.0f}", end="  ")
        print(image.shape, image.dtype)


if __name__ == "__main__":
    main()
