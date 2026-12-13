"""Benchmark: an EER movie on disk -> a torch tensor of grouped, rendered images.

Times the whole call (TIFF walk, reading, decoding, rendering, summing, and the
copy to the GPU where there is one), all groups in one launch
(``batch_size=None``; ``bench_batch_size.py`` compares batch sizes), for

* ``0.0.4``       -- eerfile 0.0.4's ``render`` (sensor resolution only), which
                     is the ``reference`` backend's ``render``, verbatim;
* ``tifffile``    -- tifffile + imagecodecs decoding frames (threaded), torch
                     summing them
                     (the ``reference`` backend of ``render_groups``);
* ``mojo``        -- the Mojo decoder, on CPU, and to an Apple / CUDA GPU both
                     ways: decoding on the CPU and copying the output
                     (``decode_on="cpu"``), or uploading the compressed frames
                     and rendering on the GPU (``decode_on="device"``).

Warm: the file in the page cache, the best of ``--repeats`` runs after a
warm-up. Cold: the first read of a fresh copy written with ``F_NOCACHE`` (macOS;
the copy's pages never enter the cache), so the read comes from the SSD.
Throughput: EER frames per second, and GB/s of compressed input.

    uv run python packages/io/eerfile/benchmarks/bench_eerfile.py [movie.eer]

Without a path it uses the test movie (EMPIAR-10973, see tests/conftest.py).
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
import time
from pathlib import Path

import torch

import eerfile
from eerfile._tiff import read_layout

F_NOCACHE = 48  # macOS fcntl
DTYPE = torch.float32


def cold_copy(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` bypassing the page cache (macOS)."""
    if dst.exists():
        dst.unlink()
    with open(src, "rb") as a, open(dst, "wb", buffering=0) as b:
        if sys.platform == "darwin":
            fcntl.fcntl(b.fileno(), F_NOCACHE, 1)
        while chunk := a.read(1 << 24):
            b.write(chunk)
        os.fsync(b.fileno())


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device: str) -> float:
    sync(device)
    t = time.perf_counter()
    result = fn()
    sync(device)
    elapsed = time.perf_counter() - t
    del result
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("movie", nargs="?", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--groups",
        type=int,
        nargs="+",
        default=[10, 10, 4],
        help="output groups at each of --factors (4x float32 is 1 GiB a group)",
    )
    parser.add_argument("--no-cold", action="store_true")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument(
        "--cold-dir", type=Path, default=Path.home() / ".cache" / "eerfile-bench"
    )
    args = parser.parse_args()
    movie = args.movie
    if movie is None:
        sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
        from eerfile_test_data import REAL_MOVIE, _data_dir

        movie = _data_dir() / REAL_MOVIE
    layout = read_layout(movie)
    n = layout.n_frames
    nbytes = int(layout.frame_nbytes.sum())
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    print(
        f"{movie.name}: {n} frames, {layout.width}x{layout.height}, "
        f"{nbytes / 1e6:.0f} MB compressed, compression {layout.compression}; "
        f"torch threads {torch.get_num_threads()}\n"
    )
    args.cold_dir.mkdir(parents=True, exist_ok=True)
    cold = args.cold_dir / "cold.eer"

    rows = []

    def run(name: str, device: str, factor: int, k: int, fn, repeats=None) -> None:
        fn_on = lambda path: lambda: fn(path)  # noqa: E731
        timed(fn_on(movie), device)  # warm-up (and Mojo build)
        repeats = args.repeats if repeats is None else repeats
        warm = min(timed(fn_on(movie), device) for _ in range(repeats))
        cold_t = float("nan")
        if not args.no_cold:
            cold_copy(movie, cold)
            cold_t = timed(fn_on(cold), device)
        used = (n // k) * k
        frac = used / n
        rows.append((name, device, factor, k, warm, cold_t, used, frac))
        print(
            f"{name:<34} {device:<4} x{factor} k={k:<4} warm {warm * 1e3:8.1f} ms "
            f"({used / warm:7.0f} frames/s, {nbytes * frac / warm / 1e9:5.2f} GB/s)  "
            f"cold {cold_t * 1e3:8.1f} ms",
            flush=True,
        )

    for factor, groups in zip(args.factors, args.groups, strict=True):
        k = n // groups
        if not args.no_baselines:
            if factor == 1:
                fluence = 10.0
                dose = fluence / n * k

                def v004(p, dose=dose, fluence=fluence):
                    return eerfile.render(
                        p, dose, total_fluence=fluence, backend="reference"
                    )

                run("eerfile 0.0.4 render (uint16)", "cpu", 1, k, v004, 2)

            def tiff(p, k=k, factor=factor):
                return list(
                    eerfile.render_groups(
                        p,
                        k,
                        super_resolution=factor,
                        batch_size=None,
                        dtype=DTYPE,
                        backend="reference",
                    )
                )

            run("tifffile+imagecodecs", "cpu", factor, k, tiff, 1)
        if factor == 1:

            def new_render(p, k=k):
                return eerfile.render(
                    p, 10.0 / n * k, total_fluence=10.0, backend="mojo"
                )

            run("mojo render (uint16)", "cpu", 1, k, new_render)
        for io in ("mmap", "read", "pread"):

            def mojo_cpu(p, k=k, factor=factor, io=io):
                return list(
                    eerfile.render_groups(
                        p,
                        k,
                        super_resolution=factor,
                        batch_size=None,
                        dtype=DTYPE,
                        io=io,
                    )
                )

            run(f"mojo cpu (io={io})", "cpu", factor, k, mojo_cpu)
        for device in devices[1:]:
            for decode_on in ("cpu", "device"):

                def mojo_gpu(p, k=k, factor=factor, device=device, d=decode_on):
                    return list(
                        eerfile.render_groups(
                            p,
                            k,
                            super_resolution=factor,
                            batch_size=None,
                            dtype=DTYPE,
                            device=device,
                            decode_on=d,
                        )
                    )

                run(
                    f"mojo -> {device} (decode_on={decode_on})",
                    device,
                    factor,
                    k,
                    mojo_gpu,
                )
    if cold.exists():
        cold.unlink()

    print(
        "\n| method | device | factor | frames/group | warm ms | frames/s | GB/s "
        "| cold ms |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for name, device, factor, k, warm, cold_t, used, frac in rows:
        print(
            f"| {name} | {device} | {factor}x | {k} | {warm * 1e3:.0f} | "
            f"{used / warm:.0f} | {nbytes * frac / warm / 1e9:.2f} | "
            f"{cold_t * 1e3:.0f} |"
        )


if __name__ == "__main__":
    main()
