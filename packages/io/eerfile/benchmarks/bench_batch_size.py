"""Benchmark: peak memory and throughput of ``render_groups`` vs ``batch_size``.

For each device and batch size, a fresh process streams every group of a
movie (``frames_per_group`` EER frames each, float32, sensor resolution) and
drops each group once it has it, as a consumer that processes groups one at a
time would. It reports the best of ``--repeats`` warm runs (file in the page
cache, Mojo already built) and the peak memory above what the process held
before the first run:

* host: the peak resident set size (``ru_maxrss``) minus the RSS before. On
  the CPU this includes the pages of the memory-mapped movie that the decoder
  reads (the compressed movie, ~145 MB for the test movie).
* GPU: the most memory torch's tensors held on the device as each group was
  yielded (MPS: ``current_allocated_memory``; CUDA: ``max_memory_allocated``),
  minus that before. The compressed frames uploaded for a launch are freed
  before it yields, so they are missed (a few MB a group).

A consumer's loop variable holds the last group of the previous launch while
the next launch allocates, so the peak is about two launches' outputs.

    uv run python packages/io/eerfile/benchmarks/bench_batch_size.py [movie.eer]

Without a path it uses the test movie (EMPIAR-10973, see tests/conftest.py).
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

import eerfile
from eerfile._tiff import read_layout

DTYPE = torch.float32


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _rss() -> int:
    try:
        import psutil
    except ImportError:  # the high-water mark instead: overstates the base
        return _max_rss()
    return psutil.Process().memory_info().rss


def _max_rss() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux: KiB


def _gpu_memory(device: str) -> int:
    if device == "mps":
        return torch.mps.current_allocated_memory()
    if device == "cuda":
        return torch.cuda.max_memory_allocated()
    return 0


def worker(
    movie: Path, device: str, k: int, batch: int, repeats: int, factor: int, stop
) -> dict:
    """One (device, batch size) in this process; batch 0 = all groups."""
    batch_size = None if batch == 0 else batch

    gpu_peak = 0

    def run() -> int:
        nonlocal gpu_peak
        n = 0
        for _group in eerfile.render_groups(
            movie,
            k,
            stop=stop,
            super_resolution=factor,
            batch_size=batch_size,
            dtype=DTYPE,
            device=device,
        ):
            n += 1
            gpu_peak = max(gpu_peak, _gpu_memory(device))
        _sync(device)
        return n

    # build / load the kernels with a small render, then measure from here
    for group in eerfile.render_groups(
        movie, 1, stop=1, dtype=torch.uint8, device=device
    ):
        del group
    _sync(device)
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    rss0, gpu0 = _rss(), _gpu_memory(device)
    times = []
    for _ in range(repeats + 1):  # the first is a warm-up
        t = time.perf_counter()
        n_groups = run()
        times.append(time.perf_counter() - t)
    return {
        "seconds": min(times[1:]),
        "n_groups": n_groups,
        "host_peak": _max_rss() - rss0,
        "gpu_peak": max(gpu_peak - gpu0, 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("movie", nargs="?", type=Path)
    parser.add_argument("--frames-per-group", type=int, default=9)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16, 0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--super-resolution", type=int, default=1)
    parser.add_argument("--stop", type=int, help="last EER frame (default: all)")
    parser.add_argument("--worker", nargs=2, metavar=("DEVICE", "BATCH"))
    args = parser.parse_args()
    movie = args.movie
    if movie is None:
        sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
        from eerfile_test_data import REAL_MOVIE, _data_dir

        movie = _data_dir() / REAL_MOVIE
    k = args.frames_per_group
    if args.worker:
        device, batch = args.worker[0], int(args.worker[1])
        r = worker(
            movie, device, k, batch, args.repeats, args.super_resolution, args.stop
        )
        print(json.dumps(r))
        return

    layout = read_layout(movie)
    n_frames = layout.n_frames if args.stop is None else args.stop
    n_groups = n_frames // k
    s = args.super_resolution
    plane_mb = layout.width * layout.height * s * s * DTYPE.itemsize / 1e6
    print(
        f"{movie.name}: {layout.n_frames} frames, {layout.width}x{layout.height}; "
        f"{n_groups} groups of {k} frames at {s}x, {DTYPE} ({plane_mb:.0f} MB a "
        "group); "
        f"torch threads {torch.get_num_threads()}\n"
    )
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    rows = []
    for device in devices:
        for batch in args.batch_sizes:
            cmd = [sys.executable, __file__, str(movie), "--worker", device, str(batch)]
            cmd += ["--frames-per-group", str(k), "--repeats", str(args.repeats)]
            cmd += ["--super-resolution", str(args.super_resolution)]
            cmd += [] if args.stop is None else ["--stop", str(args.stop)]
            out = subprocess.run(cmd, check=True, capture_output=True, text=True)
            r = json.loads(out.stdout.strip().splitlines()[-1])
            label = f"all ({r['n_groups']})" if batch == 0 else str(batch)
            frames_s = r["n_groups"] * k / r["seconds"]
            rows.append((device, label, r, frames_s))
            print(
                f"{device:<4} batch {label:>8}: {r['seconds'] * 1e3:7.1f} ms, "
                f"{frames_s:6.0f} frames/s, host peak {r['host_peak'] / 1e6:6.0f} MB, "
                f"GPU peak {r['gpu_peak'] / 1e6:6.0f} MB",
                flush=True,
            )
    print("\n| device | batch_size | ms | EER frames/s | host peak MB | GPU peak MB |")
    print("|---|---:|---:|---:|---:|---:|")
    for device, label, r, frames_s in rows:
        gpu = f"{r['gpu_peak'] / 1e6:.0f}" if device != "cpu" else "-"
        print(
            f"| {device} | {label} | {r['seconds'] * 1e3:.0f} | {frames_s:.0f} | "
            f"{r['host_peak'] / 1e6:.0f} | {gpu} |"
        )


if __name__ == "__main__":
    main()
