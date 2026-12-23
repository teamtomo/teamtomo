"""In place against copying first, for the image layouts the Mojo backend copies.

``_mojo_backend/_layouts.py`` copies a few image layouts to contiguous memory
before a sample, where that measured faster than reading them in place. This
script times both on the device at hand, over the number of points, so that
the thresholds there (``SPARSE_PIXELS_PER_POINT``,
``PACK_BICUBIC_PIXELS_PER_POINT``, and which devices ``PACK_BICUBIC_DEVICES``
lists) can be checked or re-derived:

- ``stepped``: a ``(c, h, w)`` view of every other pixel of a larger image, in
  which no voxel has a neighbour next to it in memory. Copied from 1 point per
  ``SPARSE_PIXELS_PER_POINT`` pixels.
- ``channels-last``: a ``(c, h, w)`` view of an ``(h, w, c)`` image, sampled
  bicubically. Copied on the listed devices from 1 point per
  ``PACK_BICUBIC_PIXELS_PER_POINT`` pixels, and whenever only the image needs a
  gradient.

Each row times ``sample_image_2d`` (Mojo backend) with the layout read in
place and with the copy forced, the copy included: wall time per call after
the device is synchronised, the median of ``--repeats`` calls. Output is CSV
(``layout, interp, phase, points, pixels_per_point, in_place_ms, copied_ms``).
``--backward`` also times forward+backward with the gradient of the
coordinates (``grad_coords``: a gather in both passes, the copy shared), of the
image (``grad_image``: the backward scatters it) and of both
(``grad_image_coords``), the last two for the channels-last image only (a
stepped image's gradient is always computed on a copy). A copied image's
gradient is the copy's: contiguous.

Usage:

- ``python benchmarks/bench_layouts.py --device cuda``
- ``python benchmarks/bench_layouts.py --device mps --points 100000,1000000``
"""

from __future__ import annotations

import argparse
import contextlib
import statistics
import sys
import time

import torch

from torch_image_interpolation import sample_image_2d, use_backend
from torch_image_interpolation._mojo_backend import _layouts

POINTS = (10_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 4_000_000)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _images(c: int, size: int, device: torch.device) -> dict[str, torch.Tensor]:
    big = torch.randn(c, 2 * size, 2 * size, device=device)
    return {
        "stepped": big[:, 1::2, 1::2],
        "channels-last": torch.randn(size, size, c, device=device).movedim(-1, 0),
    }


@contextlib.contextmanager
def _copying(copy: bool):
    """Force `_layouts.copies` to ``copy`` for the block."""
    real = _layouts.copies
    _layouts.copies = lambda *args, **kwargs: copy  # type: ignore[assignment]
    try:
        yield
    finally:
        _layouts.copies = real  # type: ignore[assignment]


def _time(fn, device: torch.device, repeats: int) -> float:
    fn()  # build / warm up
    times = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


def main(argv: list[str] | None = None) -> int:
    """Print the CSV for the arguments in ``argv`` (default: the command line)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--size", type=int, default=2048, help="image is (c, size, size)"
    )
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument(
        "--points", default=",".join(map(str, POINTS)), help="comma-separated"
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--backward", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    images = _images(args.channels, args.size, device)
    pixels = args.size * args.size
    print("layout,interp,phase,points,pixels_per_point,in_place_ms,copied_ms")
    for name, image in images.items():
        interps = ("bilinear", "bicubic") if name == "stepped" else ("bicubic",)
        for interp in interps:
            for n in map(int, args.points.split(",")):
                coords = torch.rand(n, 2, device=device) * (args.size - 1)
                phases = ["forward"]
                if args.backward:
                    phases += ["grad_coords"]
                    # a stepped image's gradient can't take its strides: copied
                    if name != "stepped":
                        phases += ["grad_image", "grad_image_coords"]
                for phase in phases:

                    def run(image=image, coords=coords, interp=interp, phase=phase):
                        img = image.detach().requires_grad_("image" in phase)
                        crd = coords.detach().requires_grad_("coords" in phase)
                        out = sample_image_2d(img, crd, interpolation=interp)
                        if phase != "forward":
                            inputs = [t for t in (img, crd) if t.requires_grad]
                            torch.autograd.grad(out.sum(), inputs)

                    row = []
                    for copy in (False, True):
                        with use_backend("mojo"), _copying(copy):
                            row.append(_time(run, device, args.repeats))
                    print(
                        f"{name},{interp},{phase},{n},{pixels / n:.1f},"
                        f"{row[0]:.3f},{row[1]:.3f}"
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
