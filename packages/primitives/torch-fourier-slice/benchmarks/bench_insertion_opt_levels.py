"""Speed of each GPU insertion optimisation level, relative to level 0.

The Mojo backend's insertion kernels (slices, 3D lines, 2D lines) carry their
optimisations as cumulative compile-time levels, selected at run time with the
private ``TORCH_FOURIER_SLICE_GPU_OPT`` (see ``GPU_OPT_LEVELS`` in
``_backend/_mojo/_device.mojo``): 0 is the original kernel, the default is the
highest. Every level is timed in the same process, interleaved round by round,
so drift (thermals, other jobs) hits all levels alike.

    uv run python benchmarks/bench_insertion_opt_levels.py [--out levels.csv]

Prints the median milliseconds and the speedup over level 0 per case, and with
``--out`` writes them as CSV.
"""

import argparse
import csv
import os
import statistics
import time

import torch
from scipy.spatial.transform import Rotation

from torch_fourier_slice import (
    insert_central_lines_rfft_2d,
    insert_central_lines_rfft_3d,
    insert_central_slices_rfft_3d,
    use_backend,
)
from torch_fourier_slice._backend._validation import GPU_OPT_LEVELS

CASES = [
    ("slice", box, n, interp)
    for box in (128, 256)
    for n in (64, 512)
    for interp in ("linear", "cubic")
] + [
    (kind, 256, n, interp)
    for kind in ("line3d", "line2d")
    for n in (512, 4096)
    for interp in ("linear", "cubic")
]


def make_case(kind, box, n, interp, device):
    """A closure inserting `n` random poses' rfft data into a `box` volume."""
    g = torch.Generator().manual_seed(0)
    half = box // 2 + 1
    if kind == "slice":
        rot = Rotation.random(n, random_state=0).as_matrix()
        rot = torch.tensor(rot, dtype=torch.float32, device=device)
        img = torch.randn(n, box, half, dtype=torch.complex64, generator=g).to(device)
        return lambda: insert_central_slices_rfft_3d(
            img, (box,) * 3, rot, interpolation=interp
        )
    dims = 3 if kind == "line3d" else 2
    d = torch.randn(n, dims, generator=g)
    d = (d / d.norm(dim=-1, keepdim=True)).to(device)
    lines = torch.randn(n, half, dtype=torch.complex64, generator=g).to(device)
    if dims == 3:
        return lambda: insert_central_lines_rfft_3d(
            lines, (box,) * 3, d, interpolation=interp
        )
    return lambda: insert_central_lines_rfft_2d(
        lines, (box, box), d, interpolation=interp
    )


def main():
    """Time every level of every case and print (and optionally save) them."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--out")
    args = ap.parse_args()
    sync = torch.mps.synchronize if args.device == "mps" else torch.cuda.synchronize

    def once(fn):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        return time.perf_counter() - t

    levels = range(GPU_OPT_LEVELS)
    rows = []
    with use_backend("mojo"):
        for kind, box, n, interp in CASES:
            fn = make_case(kind, box, n, interp, args.device)
            times = {lv: [] for lv in levels}
            for lv in levels:  # warm-up (and JIT) of every level
                os.environ["TORCH_FOURIER_SLICE_GPU_OPT"] = str(lv)
                for _ in range(3):
                    once(fn)
            for _ in range(args.rounds):
                for lv in levels:
                    os.environ["TORCH_FOURIER_SLICE_GPU_OPT"] = str(lv)
                    times[lv] += [once(fn) for _ in range(3)]
            ms = [statistics.median(times[lv]) * 1e3 for lv in levels]
            rows.append([kind, box, n, interp, *ms])
            print(
                f"{kind:6s} box {box} n {n:4d} {interp:6s} "
                + "  ".join(
                    f"L{lv} {m:8.3f} ms {ms[0] / m:4.2f}x" for lv, m in enumerate(ms)
                ),
                flush=True,
            )
    os.environ.pop("TORCH_FOURIER_SLICE_GPU_OPT")
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kind", "box", "n", "interp"] + [f"L{lv}_ms" for lv in levels])
            w.writerows(rows)


if __name__ == "__main__":
    main()
