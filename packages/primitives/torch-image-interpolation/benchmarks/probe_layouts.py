"""Channels-last and stepped images across sizes: the numbers ``_layouts`` rests on.

``_mojo_backend/_layouts.py`` reads a dense image in place (channels-last read as
pixel runs, ``_mojo/_interp.mojo``), except to scatter its gradient alone on some
CUDA devices (``scatter_copy_bytes``), and copies a sparse one from one point per
``SPARSE_VOXELS_PER_STENCIL_ROW`` voxels per row of its stencil. This script
times what both choices rest on, with the copy rules switched off so that each
kernel reads its input where it lies. Every row is the median wall time of a
forward or forward+backward call, in ms (CSV on stdout):

- ``dense`` rows: a channels-last ``(c, h, w)`` image, bicubic, at 1 and 4
  pixels per point, 32 MB to 1 GB, 1-16 channels. Variants: ``in_place`` (its
  pixel runs moved 4 floats at a time), ``unaligned`` (the same layout one float
  off a vector's alignment: one float at a time), ``planar`` (its contiguous
  copy, the copy not included) and ``copy`` (``contiguous()`` alone).
  ``in_place <= planar + copy`` says a dense image needs no copy: expect it on
  every row but ``grad_image`` ones of images ``scatter_copy_bytes`` covers.
- ``stepped`` rows: a ``[..., ::2, ::2]`` view, ``in_place`` against
  ``copied`` first (the copy included), at 1-64 voxels per point: where they
  cross, divided by the rows of the stencil (1 nearest, 2 bilinear, 4 bicubic
  and trilinear), should be about ``SPARSE_VOXELS_PER_STENCIL_ROW``.

On a commit without ``_layouts`` (before non-contiguous inputs were read in
place) every variant is copied first: run it there too, for the baseline.

Usage: ``python benchmarks/probe_layouts.py > probe.csv`` (CUDA, ~15 min, ~4 GB);
``--device mps --small`` for a quick run of smaller shapes.
"""

from __future__ import annotations

import argparse
import statistics
import time
from functools import partial

import torch

from torch_image_interpolation import sample_image_2d, sample_image_3d, use_backend

try:
    from torch_image_interpolation._mojo_backend import _layouts
except ImportError:  # copies every non-contiguous image
    _layouts = None

DENSE = [(1, 4096), (4, 1024), (8, 1024), (16, 1024), (4, 2048), (8, 2048),
         (16, 2048), (4, 2560), (4, 3072), (4, 4096)]  # fmt: skip
STEPPED = [(2, 4, 2048, ("nearest", "bilinear", "bicubic")),
           (2, 1, 4096, ("nearest", "bilinear", "bicubic")),
           (3, 1, 128, ("nearest", "trilinear")),
           (3, 1, 256, ("nearest", "trilinear"))]  # fmt: skip
PHASES = ("forward", "grad_coords", "grad_image", "grad_image_coords")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _ms(fn, device: torch.device, repeats: int) -> float:
    fn()  # build / warm up
    times = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


def _run(sample, image, coords, interp, phase, copy=False):
    img = (image.contiguous() if copy else image).detach()
    img.requires_grad_("image" in phase)
    crd = coords.detach().requires_grad_("coords" in phase)
    out = sample(img, crd, interpolation=interp)
    if phase != "forward":
        torch.autograd.grad(out.sum(), [t for t in (img, crd) if t.requires_grad])


def _dense(device, shapes, repeats):
    for c, size in shapes:
        flat = torch.randn(size * size * c + 4, device=device)
        images = {
            "in_place": flat[4:].view(size, size, c).movedim(-1, 0),
            "unaligned": flat[1 : 1 + size * size * c]
            .view(size, size, c)
            .movedim(-1, 0),
        }
        images["planar"] = images["in_place"].contiguous()
        copy = _ms(images["in_place"].contiguous, device, repeats)
        for per_point in (1, 4):
            n = size * size // per_point
            crd = torch.rand(n, 2, device=device) * (size - 1)
            head = f"dense,{c},{size},2,bicubic,{n},{per_point}"
            print(f"{head},copy,copy,{copy:.3f}")
            for phase in PHASES:
                for name, img in images.items():
                    run = partial(_run, sample_image_2d, img, crd, "bicubic", phase)
                    t = _ms(run, device, repeats)
                    print(f"{head},{phase},{name},{t:.3f}", flush=True)


def _stepped(device, cases, repeats):
    for ndim, c, size, interps in cases:
        big = torch.randn(c, *(2 * size,) * ndim, device=device)
        image = big[(slice(None),) + (slice(None, None, 2),) * ndim]
        sample = sample_image_2d if ndim == 2 else sample_image_3d
        for interp in interps:
            for per_point in (1, 2, 4, 8, 16, 32, 64):
                n = size**ndim // per_point
                crd = torch.rand(n, ndim, device=device) * (size - 1)
                head = f"stepped,{c},{size},{ndim},{interp},{n},{per_point}"
                for phase in ("forward", "grad_coords"):
                    for name, copy in (("in_place", False), ("copied", True)):
                        run = partial(_run, sample, image, crd, interp, phase, copy)
                        t = _ms(run, device, repeats)
                        print(f"{head},{phase},{name},{t:.3f}", flush=True)


def main() -> None:
    """Print the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--small", action="store_true", help="shapes / 16 per axis")
    args = parser.parse_args()
    device = torch.device(args.device)
    dense, stepped = DENSE, STEPPED
    if args.small:
        dense = [(c, size // 16) for c, size in dense]
        stepped = [(d, c, size // 16, i) for d, c, size, i in stepped]
    if _layouts is not None:  # read in place everywhere; copies are timed apart
        _layouts.copies = lambda *args, **kwargs: False  # type: ignore[assignment]
    print("kind,c,size,ndim,interp,points,per_point,phase,variant,ms")
    with use_backend("mojo"):
        _dense(device, dense, args.repeats)
        _stepped(device, stepped, args.repeats)


if __name__ == "__main__":
    main()
