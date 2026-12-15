"""Time and peak memory of the reconstruction, end to end, against the oracle.

Each (case, device, implementation, primitive backend) runs in its own process,
so peak memory is that run's alone. Prints a markdown table, e.g.

    uv run python benchmarks/bench_reconstruct.py --devices cpu mps
    uv run python benchmarks/bench_reconstruct.py --quick   # small sizes

Cases:

* ``tomogram``: 41 tilts of 1024 x 1024 at 10 A -> a 512 x 1024 x 1024 tomogram,
  ``sidelength=64`` (96^3 patches, 192^3 padded boxes, 2048 patches).
* ``subvolumes``: 128 subvolumes of 96^3 from the same tilt series.

Implementations:

* ``package``: ``torch_reconstruct_tomogram`` (default ``max_memory_gb``).
* ``oracle``: the straightforward pipeline in ``tests/_oracle.py``, i.e. the
  package before it was optimised (16 patches at a time for the tomogram:
  all at once needs ~150 GB here).

``--tfs-backends auto reference`` (``torch`` before the backend was renamed) also
runs torch-fourier-slice's plain-torch backend under
either, to show what the primitives' fast backends contribute.

Peak memory is the peak resident set size of the process above its baseline
after loading the images (CPU), or the peak of
``torch.mps.current_allocated_memory()`` sampled every millisecond (MPS).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import warnings

CASES = {
    "tomogram": {
        "n_tilts": 41,
        "image_size": 1024,
        "volume_shape": (512, 1024, 1024),
        "sidelength": 64,
    },
    "subvolumes": {"n_tilts": 41, "image_size": 1024, "n": 128, "sidelength": 96},
}
QUICK = {
    "tomogram": {
        "n_tilts": 41,
        "image_size": 512,
        "volume_shape": (128, 512, 512),
        "sidelength": 64,
    },
    "subvolumes": {"n_tilts": 41, "image_size": 512, "n": 32, "sidelength": 96},
}


class PeakSampler:
    def __init__(self, device):
        import psutil
        import torch

        self.device = device
        self.proc = psutil.Process()
        self.torch = torch
        self.peak = 0
        self.base = self._now()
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
        self.peak = self.base
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join()
        self.peak = max(self.peak, self._now())


def run_one(case, device, impl, tfs_backend, quick, repeats):
    warnings.filterwarnings("ignore")
    import torch
    import torch_fourier_slice as tfs

    sys.path.insert(0, os.path.dirname(__file__))
    from _synthetic import synthetic_tilt_series

    import torch_reconstruct_tomogram as trt

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
    import _oracle

    cfg = (QUICK if quick else CASES)[case]
    tfs.set_backend(tfs_backend)
    ts, images = synthetic_tilt_series(
        n_tilts=cfg["n_tilts"], image_size=cfg["image_size"], device=device
    )

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    g = torch.Generator().manual_seed(0)
    pts = (torch.rand(cfg.get("n", 1), 3, generator=g) - 0.5) * torch.tensor(
        [1500.0, 8000, 8000]
    )
    pts = pts.to(device)

    def call():
        if case == "tomogram":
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

    # warm up (builds/loads kernels)
    t0 = time.perf_counter()
    out = call()
    sync()
    first = time.perf_counter() - t0
    del out
    if device == "mps":
        torch.mps.empty_cache()
    times = []
    with PeakSampler(device) as sampler:
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = call()
            sync()
            times.append(time.perf_counter() - t0)
            del out
    return {
        "case": case,
        "device": device,
        "impl": impl,
        "tfs": tfs_backend,
        "first_s": first,
        "time_s": min(times),
        "peak_gb": (sampler.peak - sampler.base) / 1024**3,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", nargs="+", default=["cpu"])
    p.add_argument("--cases", nargs="+", default=list(CASES))
    p.add_argument(
        "--impls",
        nargs="+",
        default=["oracle", "package"],
    )
    p.add_argument("--tfs-backends", nargs="+", default=["auto"])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--json-out")
    p.add_argument("--_one", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._one:
        case, device, impl, tfs_backend = args._one.split(",")
        print(
            "RESULT "
            + json.dumps(
                run_one(case, device, impl, tfs_backend, args.quick, args.repeats)
            )
        )
        return

    rows = []
    for case in args.cases:
        for device in args.devices:
            for tfs_backend in args.tfs_backends:
                for impl in args.impls:
                    cmd = [
                        sys.executable,
                        __file__,
                        "--_one",
                        f"{case},{device},{impl},{tfs_backend}",
                        "--repeats",
                        str(args.repeats),
                    ] + (["--quick"] if args.quick else [])
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    line = [
                        x for x in res.stdout.splitlines() if x.startswith("RESULT ")
                    ]
                    if not line:
                        err = (res.stderr.strip().splitlines() or ["?"])[-1]
                        row = {
                            "case": case,
                            "device": device,
                            "impl": impl,
                            "tfs": tfs_backend,
                            "error": err[:80],
                        }
                    else:
                        row = json.loads(line[0][7:])
                    rows.append(row)
                    print(json.dumps(row), file=sys.stderr, flush=True)

    print(
        "| case | device | tfs backend | implementation | time (s) | first call (s) | peak mem (GB) |"
    )
    print("|---|---|---|---|---:|---:|---:|")
    for r in rows:
        if "error" in r:
            print(
                f"| {r['case']} | {r['device']} | {r['tfs']} | {r['impl']} | error: {r['error']} | | |"
            )
        else:
            print(
                f"| {r['case']} | {r['device']} | {r['tfs']} | {r['impl']} | "
                f"{r['time_s']:.2f} | {r['first_s']:.2f} | {r['peak_gb']:.2f} |"
            )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
