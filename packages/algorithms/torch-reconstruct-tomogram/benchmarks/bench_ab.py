"""Interleaved A/B timing of the package vs the oracle (``tests/_oracle.py``).

On a shared or thermally throttled machine, absolute times drift between
runs. Alternating the two call by call, in one process, exposes
both to the same conditions; the median of the per-pair ratios is robust to it.

    uv run python benchmarks/bench_ab.py --device mps --case tomogram --pairs 5
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
import warnings

import torch
from _synthetic import synthetic_tilt_series

import torch_reconstruct_tomogram as trt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
import _oracle

CASES = {
    # a quarter-depth slab of the realistic tomogram (same patch pipeline)
    "tomogram": {
        "image_size": 1024,
        "volume_shape": (128, 1024, 1024),
        "sidelength": 64,
    },
    # as many 96^3 subvolumes as the oracle fits in memory on a 24 GB Mac
    "subvolumes": {"image_size": 1024, "n": 48, "sidelength": 96},
}


def main():
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--case", default="tomogram", choices=list(CASES))
    p.add_argument("--pairs", type=int, default=5)
    args = p.parse_args()
    cfg = CASES[args.case]
    device = args.device

    ts, images = synthetic_tilt_series(image_size=cfg["image_size"], device=device)

    def sync():
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    g = torch.Generator().manual_seed(0)
    pts = (torch.rand(cfg.get("n", 1), 3, generator=g) - 0.5) * torch.tensor(
        [1500.0, 8000, 8000]
    )
    pts = pts.to(device)

    def call(impl):
        if args.case == "tomogram":
            if impl == "oracle":
                return _oracle.reconstruct_tomogram(
                    ts, images, cfg["volume_shape"], cfg["sidelength"], batch_size=16
                )
            return trt.reconstruct_tomogram(
                ts,
                cfg["volume_shape"],
                cfg["sidelength"],
                images=images,
                preprocess=False,
            )
        if impl == "oracle":
            return _oracle.reconstruct_subvolume(ts, images, pts, cfg["sidelength"])
        return trt.reconstruct_subvolume(
            ts, pts, cfg["sidelength"], images=images, preprocess=False
        )

    def timed(impl):
        sync()
        t0 = time.perf_counter()
        out = call(impl)
        sync()
        del out
        if device == "mps":
            torch.mps.empty_cache()
        return time.perf_counter() - t0

    timed("oracle")
    timed("package")  # warm up both
    oracle_t, package_t = [], []
    for _ in range(args.pairs):
        oracle_t.append(timed("oracle"))
        package_t.append(timed("package"))
    ratios = [r / f for r, f in zip(oracle_t, package_t, strict=True)]
    print(
        f"{args.case} {device}: oracle median {statistics.median(oracle_t):.2f} s, "
        f"package median {statistics.median(package_t):.2f} s, speed-up median "
        f"{statistics.median(ratios):.2f}x (min {min(ratios):.2f}, max {max(ratios):.2f})"
    )


if __name__ == "__main__":
    main()
