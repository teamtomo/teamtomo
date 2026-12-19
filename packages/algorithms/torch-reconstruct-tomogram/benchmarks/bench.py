"""Time and peak memory of the reconstruction against the test reference.

Each (case, device, implementation, ``max_memory_gb``) runs in its own process,
one after another, so its peak memory is its own and no two runs compete for
the machine. Run it on an idle machine: the times of separate processes are
only comparable when nothing else is running. Prints a markdown table, e.g.

    uv run python benchmarks/bench.py --devices cpu mps
    uv run python benchmarks/bench.py --max-memory-gb 0.5 1 2 4 8
    uv run python benchmarks/bench.py --quick   # small sizes, a smoke test

Cases (41 tilts of 1024 x 1024 at 10 A, white noise):

* ``tomogram``: a 128 x 1024 x 1024 slab, ``sidelength=64`` (512 patches of
  96^3 in 192^3 padded boxes).
* ``subvolumes``: 48 subvolumes of 96^3.

Implementations:

* ``package``: ``torch_reconstruct_tomogram``, once per ``--max-memory-gb``.
* ``reference``: the same pipeline written plainly in ``tests/_reference.py``
  (16 patches at a time for the tomogram, all subvolumes at once).

Time is the median of ``--repeats`` calls after one warm-up call. Peak memory
is the peak resident set size above the baseline after loading the images
(CPU), or the peak of ``torch.mps.current_allocated_memory()`` (MPS), sampled
every millisecond.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import warnings

CASES = {
    "tomogram": {"image_size": 1024, "volume_shape": (128, 1024, 1024)},
    "subvolumes": {"image_size": 1024, "n": 48, "sidelength": 96},
}
QUICK = {
    "tomogram": {"image_size": 512, "volume_shape": (64, 512, 512)},
    "subvolumes": {"image_size": 512, "n": 16, "sidelength": 96},
}
N_TILTS = 41
TOMOGRAM_SIDELENGTH = 64
REFERENCE_TOMOGRAM_BATCH = 16


def synthetic_tilt_series(image_size, device):
    """A +-60 degree tilt series with a tilted axis, small shifts, noise images.

    The image content does not affect the run time, only the sizes do.
    """
    import torch
    from torch_tilt_series import TiltSeries

    g = torch.Generator().manual_seed(0)
    ts = TiltSeries(
        tilt_angles=torch.linspace(-60, 60, N_TILTS),
        tilt_axis_angle=torch.tensor(85.3),
        sample_translations=torch.randn(N_TILTS, 2, generator=g) * 20.0,
        pixel_spacing=10.0,
        device=device,
    )
    images = torch.randn(N_TILTS, image_size, image_size, generator=g)
    return ts, images.to(device)


class PeakSampler:
    def __init__(self, device):
        import psutil
        import torch

        self.device = device
        self.proc = psutil.Process()
        self.torch = torch
        self.base = self.peak = self._now()
        self._stop = threading.Event()

    def _now(self):
        if self.device == "mps":
            return self.torch.mps.current_allocated_memory()
        return self.proc.memory_info().rss

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._now())
            time.sleep(0.001)

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join()
        self.peak = max(self.peak, self._now())


def run_one(case, device, impl, max_memory_gb, quick, repeats):
    warnings.filterwarnings("ignore")
    import torch

    import torch_reconstruct_tomogram as trt

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
    import _reference

    cfg = (QUICK if quick else CASES)[case]
    ts, images = synthetic_tilt_series(cfg["image_size"], device)
    g = torch.Generator().manual_seed(0)
    points = (torch.rand(cfg.get("n", 1), 3, generator=g) - 0.5) * torch.tensor(
        [1500.0, 8000, 8000]
    )
    points = points.to(device)

    def call():
        if case == "tomogram":
            shape = cfg["volume_shape"]
            if impl == "reference":
                return _reference.reconstruct_tomogram(
                    ts,
                    images,
                    shape,
                    TOMOGRAM_SIDELENGTH,
                    batch_size=REFERENCE_TOMOGRAM_BATCH,
                )
            return trt.reconstruct_tomogram(
                ts,
                shape,
                TOMOGRAM_SIDELENGTH,
                images=images,
                preprocess=False,
                max_memory_gb=max_memory_gb,
            )
        if impl == "reference":
            return _reference.reconstruct_subvolume(
                ts, images, points, cfg["sidelength"]
            )
        return trt.reconstruct_subvolume(
            ts,
            points,
            cfg["sidelength"],
            images=images,
            preprocess=False,
            max_memory_gb=max_memory_gb,
        )

    def timed():
        if device == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        out = call()
        if device == "mps":
            torch.mps.synchronize()
        del out
        return time.perf_counter() - t0

    timed()  # warm-up: loads the kernels, fills the allocator caches
    if device == "mps":
        torch.mps.empty_cache()
    with PeakSampler(device) as sampler:
        times = [timed() for _ in range(repeats)]
    return {
        "case": case,
        "device": device,
        "impl": impl,
        "max_memory_gb": max_memory_gb,
        "times": times,
        "peak_gb": (sampler.peak - sampler.base) / 1024**3,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", nargs="+", default=["cpu"])
    p.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    p.add_argument(
        "--impls",
        nargs="+",
        default=["reference", "package"],
        choices=["reference", "package"],
    )
    p.add_argument("--max-memory-gb", nargs="+", type=float, default=[2.0])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--json-out")
    p.add_argument("--_one", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._one:
        case, device, impl, gb = args._one.split(",")
        row = run_one(case, device, impl, float(gb), args.quick, args.repeats)
        print("RESULT " + json.dumps(row))
        return

    rows = []
    for case in args.cases:
        for device in args.devices:
            runs = [("reference", 0.0)] if "reference" in args.impls else []
            if "package" in args.impls:
                runs += [("package", gb) for gb in args.max_memory_gb]
            for impl, gb in runs:
                cmd = [
                    sys.executable,
                    __file__,
                    f"--_one={case},{device},{impl},{gb}",
                    f"--repeats={args.repeats}",
                ] + (["--quick"] if args.quick else [])
                res = subprocess.run(cmd, capture_output=True, text=True)
                result = [x for x in res.stdout.splitlines() if x.startswith("RESULT ")]
                if result:
                    row = json.loads(result[0][len("RESULT ") :])
                else:
                    error = (res.stderr.strip().splitlines() or ["?"])[-1][:80]
                    row = {
                        "case": case,
                        "device": device,
                        "impl": impl,
                        "max_memory_gb": gb,
                        "error": error,
                    }
                rows.append(row)
                print(json.dumps(row), file=sys.stderr, flush=True)

    print(
        "| case | device | implementation | max_memory_gb | time (s, median) "
        "| range (s) | speed-up | peak memory (GB) |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|")
    reference = {}
    for r in rows:
        impl = r["impl"]
        gb = "" if impl == "reference" else f"{r['max_memory_gb']:g}"
        if "error" in r:
            print(
                f"| {r['case']} | {r['device']} | {impl} | {gb} | error: {r['error']} | | | |"
            )
            continue
        t = statistics.median(r["times"])
        if impl == "reference":
            reference[r["case"], r["device"]] = t
        ref = reference.get((r["case"], r["device"]))
        speedup = f"{ref / t:.2f}x" if ref else ""
        print(
            f"| {r['case']} | {r['device']} | {impl} | {gb} | {t:.2f} | "
            f"{min(r['times']):.2f}-{max(r['times']):.2f} | {speedup} | "
            f"{r['peak_gb']:.2f} |"
        )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
