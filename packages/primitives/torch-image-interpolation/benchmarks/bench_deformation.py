"""Benchmark ``apply_deformation_field`` on the torch and Mojo backends.

Resamples ``t`` random ``(size, size)`` frames through a random Catmull-Rom
shift field (``(t, 2, 5, 5)`` control points, a few pixels) and reports the
median wall time of a call over ``--repeats`` runs, after one warm-up call
that builds and loads the kernels. Each row is one (device, backend, size,
frames, interpolation, output) combination. The torch backend is skipped on
``mps`` for bicubic sampling, which ``grid_sample`` can't do there with border
padding.

Usage:

- ``python benchmarks/bench_deformation.py``  (CPU and, if present, the GPU)
- ``python benchmarks/bench_deformation.py --sizes 4096 --frames 40 --devices mps``
"""

from __future__ import annotations

import argparse
import functools
import statistics
import time

import torch

import torch_image_interpolation as tii

print = functools.partial(print, flush=True)  # noqa: A001  (progress in pipes)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _time(fn, device: torch.device, repeats: int) -> float:
    fn()
    _sync(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    """Run the benchmark and print CSV rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", default="1024,4096")
    parser.add_argument("--frames", default="40")
    parser.add_argument("--devices", default=None, help="default: cpu and the GPU")
    parser.add_argument("--backends", default="torch,mojo")
    parser.add_argument("--interpolations", default="bicubic,bilinear")
    parser.add_argument("--outputs", default="frames,sum")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if args.devices is None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        elif torch.backends.mps.is_available():
            devices.append("mps")
    else:
        devices = args.devices.split(",")

    print("device,backend,size,frames,interpolation,output,ms,ms_per_frame")
    for device_name in devices:
        device = torch.device(device_name)
        for size in map(int, args.sizes.split(",")):
            for t in map(int, args.frames.split(",")):
                generator = torch.Generator().manual_seed(0)
                frames = torch.rand((t, size, size), generator=generator).to(device)
                shifts = (3 * torch.randn((t, 2, 5, 5), generator=generator)).to(device)
                for backend in args.backends.split(","):
                    for interpolation in args.interpolations.split(","):
                        if (backend, device.type, interpolation) == (
                            "torch",
                            "mps",
                            "bicubic",
                        ):
                            continue
                        for output in args.outputs.split(","):

                            def call(
                                frames=frames,
                                shifts=shifts,
                                backend=backend,
                                interpolation=interpolation,
                                output=output,
                            ):
                                with tii.use_backend(backend):
                                    return tii.apply_deformation_field(
                                        frames,
                                        shifts,
                                        interpolation=interpolation,
                                        output=output,
                                    )

                            seconds = _time(call, device, args.repeats)
                            print(
                                f"{device_name},{backend},{size},{t},{interpolation},"
                                f"{output},{1e3 * seconds:.1f},{1e3 * seconds / t:.2f}"
                            )


if __name__ == "__main__":
    main()
