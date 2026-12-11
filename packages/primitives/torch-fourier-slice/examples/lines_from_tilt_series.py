"""Read 3D central lines of a volume straight out of a tilt series.

The projection-slice theorem, applied twice. A projection's 2D Fourier transform
is a central *slice* of the volume's 3D transform; a line through the origin of
that slice is a line through the origin of the 3D transform. So for a tilt image
taken with the rotation ``M_t`` (microscope-from-sample: the image is the
volume rotated by ``M_t`` and projected along z), the **2D central line** of the
image along the in-plane direction ``u = (uy, ux)`` is the **3D central line** of
the volume along

    ``d = M_t^T (0, uy, ux)``  (zyx)

This example checks that identity numerically with the public rfft layer:

1. **Simulate** a small volume of Gaussian blobs and a +-60 degree tilt series
   of it with :func:`project_3d_to_2d`.
2. **Lines from the volume**: :func:`extract_central_lines_rfft_3d` on the
   volume's rfft, along the directions ``M_t^T (0, uy, ux)``.
3. **Lines from the images**: :func:`extract_central_lines_rfft_2d` on each tilt
   image's rfft, along ``(uy, ux)``. The two sets agree.
4. **Off-centre**: lines about a point that is *not* the volume's centre. Project
   the point into every tilt, crop a patch around it with sub-pixel precision
   (``torch-subpixel-crop``), window it, and extract lines from the patches.
   They match the 3D lines of the object at that point, recentred with
   ``shifts_3d``.

Conventions worth knowing (see the ``torch_fourier_slice`` docstring):

- the rfft layer wants **DC at the array origin**: ``ifftshift`` a centred
  image or volume (centre at pixel ``n // 2``) before ``rfftn``;
- the rfft layer does no padding or gridding correction (the real-space layer
  does both), so ``padded_rfft`` below does them by hand. To read lines at the
  same frequencies from a padded transform pass ``output_length``: line index
  ``k`` samples frequency ``k / output_length`` cycles per (unpadded) pixel;
- interpolation is ``"cubic"`` everywhere. The projection, and both line
  extractions, interpolate the transform off its grid; with ``"linear"`` the
  projector's own interpolation error alone is ~5% at twofold padding, which
  would swamp the comparison. Cubic brings the whole chain under 1%;
- all vectors and matrices below are zyx (``zyx_matrices=True``,
  ``zyx_directions=True``, ``yx_directions=True``).

Prerequisites: ``uv sync`` at the repository root (it needs
``torch-subpixel-crop``; matplotlib, for the figure, is optional).

Run (about a second on a CPU once the kernels are built)::

    uv run --with matplotlib python \
        packages/primitives/torch-fourier-slice/examples/lines_from_tilt_series.py

Environment:
    ``DEMO_DEVICE``   ``cpu`` (default), ``mps`` or ``cuda``.
    ``DEMO_NO_SHOW``  set to skip the interactive window (the PNG is still written).

Running it is the check: it asserts that the two sets of lines agree.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_subpixel_crop import subpixel_crop_2d

from torch_fourier_slice import (
    extract_central_lines_rfft_2d_multichannel,
    extract_central_lines_rfft_3d,
    project_3d_to_2d,
)

BOX = 64  # volume side, pixels
TILT_ANGLES = torch.arange(-60.0, 61.0, 3.0)  # degrees, about the y axis
N_DIRECTIONS = 12  # in-plane line directions per tilt, over [0, 180) degrees
PATCH = 24  # side of the patch cropped around the off-centre point
POINT = torch.tensor([4.0, -14.3, 7.6])  # off-centre point, zyx pixels from centre
INTERPOLATION = "cubic"  # for the projection and both line extractions
TOLERANCE = 0.01  # max relative L2 error between the 2D and 3D lines


# --- synthetic data ------------------------------------------------------------


def blobs(centres: torch.Tensor, sigma: float, box: int = BOX) -> torch.Tensor:
    """A ``(box,) * 3`` volume of unit Gaussian blobs at zyx ``centres``.

    Centres are in pixels relative to the box centre, voxel ``box // 2``.
    """
    grid = torch.arange(box, dtype=torch.float32) - box // 2
    z, y, x = torch.meshgrid(grid, grid, grid, indexing="ij")
    zyx = torch.stack([z, y, x], dim=-1)  # (box, box, box, 3)
    volume = torch.zeros(box, box, box)
    for centre in centres:
        distance2 = ((zyx - centre) ** 2).sum(dim=-1)
        volume += torch.exp(-distance2 / (2 * sigma**2))
    return volume


def particle(centre: torch.Tensor, seed: int) -> torch.Tensor:
    """A small asymmetric cluster of blobs (radius ~6 px) at zyx ``centre``."""
    generator = torch.Generator().manual_seed(seed)
    offsets = 4.0 * (torch.rand(8, 3, generator=generator) - 0.5) * 2
    return blobs(centre + offsets, sigma=1.5)


def tilt_matrices(angles_degrees: torch.Tensor) -> torch.Tensor:
    """``(n, 3, 3)`` zyx rotations about y: ``M_t``, microscope-from-sample."""
    theta = torch.deg2rad(angles_degrees)
    c, s = torch.cos(theta), torch.sin(theta)
    zero, one = torch.zeros_like(theta), torch.ones_like(theta)
    return torch.stack(
        [
            torch.stack([c, zero, -s], dim=-1),  # z' =  c z - s x
            torch.stack([zero, one, zero], dim=-1),  # y' = y
            torch.stack([s, zero, c], dim=-1),  # x' =  s z + c x
        ],
        dim=-2,
    )


def in_plane_directions(n: int) -> torch.Tensor:
    """``(n, 2)`` unit yx vectors evenly spread over [0, 180) degrees."""
    phi = torch.arange(n) * math.pi / n
    return torch.stack([torch.sin(phi), torch.cos(phi)], dim=-1)


# --- the rfft layer: DC at the origin, padded twofold ----------------------------


def padded_rfft(x: torch.Tensor, ndim: int) -> torch.Tensor:
    """Pad twofold, gridding-correct, move the centre to the origin, rfft.

    - The centre pixel ``n // 2`` lands on pixel ``n`` of the ``2n`` box, which
      ``ifftshift`` moves to the origin -- the layout the rfft layer expects.
    - Interpolating the transform multiplies real space by the interpolation
      kernel's Fourier transform along each axis; for Catmull-Rom cubic that is
      ``sinc**3 * (3 sinc - 2 cos(pi v))`` at ``v = r / 2n`` (``sinc**2`` for
      linear). Dividing it out first is the gridding correction
      :func:`project_3d_to_2d` applies to the volume it projects.
    """
    n = x.shape[-1]
    x = F.pad(x, [n // 2, n - n // 2] * ndim)
    v = (torch.arange(2 * n, device=x.device) - n) / (2 * n)
    sinc = torch.sinc(v)
    apodization = sinc**3 * (3 * sinc - 2 * torch.cos(math.pi * v))
    for axis in range(-ndim, 0):
        shape = [1] * ndim
        shape[axis] = 2 * n
        x = x / apodization.reshape(shape)
    dims = tuple(range(-ndim, 0))
    return torch.fft.rfftn(torch.fft.ifftshift(x, dim=dims), dim=dims)


def relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """``||a - b|| / ||b||`` over all lines."""
    return ((a - b).abs().norm() / b.abs().norm()).item()


def lines_from_volume(
    volume: torch.Tensor,
    tilts: torch.Tensor,
    directions_2d: torch.Tensor,
    output_length: int,
    shifts_3d: torch.Tensor | None = None,
) -> torch.Tensor:
    """3D central lines along ``M_t^T (0, uy, ux)``: ``(n_tilts, n_dirs, w)``."""
    n_tilts, n_dirs = len(tilts), len(directions_2d)
    in_plane = F.pad(directions_2d, [1, 0])  # (n_dirs, 3) zyx, z = 0
    # d = M^T u for every (tilt, direction): row vector u @ M
    directions_3d = torch.einsum("dj,tjk->tdk", in_plane, tilts)
    if shifts_3d is not None:
        shifts_3d = shifts_3d.expand(n_tilts * n_dirs, 3)
    lines = extract_central_lines_rfft_3d(
        padded_rfft(volume, ndim=3),
        directions_3d.reshape(-1, 3),
        shifts_3d=shifts_3d,
        output_length=output_length,
        zyx_directions=True,
        zyx_shifts=True,
        interpolation=INTERPOLATION,
    )
    return lines.reshape(n_tilts, n_dirs, -1)


def lines_from_images(
    images: torch.Tensor, directions_2d: torch.Tensor, output_length: int
) -> torch.Tensor:
    """2D central lines of each image along ``(uy, ux)``: ``(n_tilts, n_dirs, w)``."""
    lines = extract_central_lines_rfft_2d_multichannel(
        padded_rfft(images, ndim=2),
        directions_2d,
        output_length=output_length,
        yx_directions=True,
        interpolation=INTERPOLATION,
    )  # (n_dirs, n_tilts, w)
    return lines.transpose(0, 1)


def soft_circular_window(side: int, radius: float, edge: float) -> torch.Tensor:
    """1 inside ``radius``, a raised-cosine fall to 0 over ``edge`` pixels."""
    grid = torch.arange(side, dtype=torch.float32) - side // 2
    r = (grid[:, None] ** 2 + grid[None, :] ** 2).sqrt()
    ramp = ((r - radius) / edge).clamp(0, 1)
    return 0.5 * (1 + torch.cos(math.pi * ramp))


# --- the demo --------------------------------------------------------------------


def main() -> None:
    """Project, extract lines both ways, compare, plot."""
    device = os.environ.get("DEMO_DEVICE", "cpu")
    tilts = tilt_matrices(TILT_ANGLES).to(device)
    directions = in_plane_directions(N_DIRECTIONS).to(device)

    # two particles at different heights along the tilt axis (y), so their
    # projections never overlap however far the stage tilts
    target = particle(POINT, seed=1)
    other = particle(torch.tensor([-5.0, 13.0, -9.0]), seed=2)
    volume = (target + other).to(device)
    images = project_3d_to_2d(  # (n_tilts, h, w)
        volume, tilts, zyx_matrices=True, interpolation=INTERPOLATION
    )
    print(
        f"volume {tuple(volume.shape)}, {len(tilts)} tilts "
        f"({TILT_ANGLES[0]:.0f} to {TILT_ANGLES[-1]:.0f} deg), "
        f"{N_DIRECTIONS} line directions per tilt, on {device}\n"
    )

    # --- 1. central lines: 2D (from the images) vs 3D (from the volume) ---------
    from_images = lines_from_images(images, directions, output_length=BOX)
    from_volume = lines_from_volume(volume, tilts, directions, output_length=BOX)
    central_error = relative_error(from_images, from_volume)
    print("central lines, tilt image (2D) vs volume (3D)")
    print(f"    relative L2 error: {central_error:.4f}")

    # --- 2. off-centre: lines about POINT, from patches cropped out of each tilt -
    # the point's position in each image: rotate, drop z, offset by the centre
    projected = (tilts @ POINT.to(device))[:, 1:] + BOX // 2  # (n_tilts, 2) yx
    patches = subpixel_crop_2d(images, projected, sidelength=PATCH)
    window = soft_circular_window(PATCH, radius=PATCH / 2 - 4, edge=3).to(device)
    patches = patches * window
    from_patches = lines_from_images(patches, directions, output_length=PATCH)

    # the same lines from the volume: only the target particle, moved from
    # POINT to the origin by the shifts_3d phase ramp
    from_target = lines_from_volume(
        target.to(device),
        tilts,
        directions,
        output_length=PATCH,
        shifts_3d=-POINT.to(device),
    )
    patch_error = relative_error(from_patches, from_target)
    point = ", ".join(f"{c:g}" for c in POINT.tolist())
    print(f"\noff-centre lines at zyx ({point}) px, {PATCH}-px patches")
    print(f"    relative L2 error: {patch_error:.4f}")

    _figure(
        images, projected, patches, from_images, from_volume, from_patches, from_target
    )

    assert central_error < TOLERANCE, f"central lines disagree: {central_error:.4f}"
    assert patch_error < TOLERANCE, f"off-centre lines disagree: {patch_error:.4f}"
    print(f"\nboth agree to within {TOLERANCE:.0%}")


def _figure(
    images, projected, patches, from_images, from_volume, from_patches, from_target
) -> None:
    """Tilt images and patches, and a 2D-vs-3D line comparison for each case."""
    try:
        import matplotlib

        if os.environ.get("DEMO_NO_SHOW"):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed -- skipping the figure")
        return

    images, projected, patches = images.cpu(), projected.cpu(), patches.cpu()
    shown = [0, len(images) // 2, len(images) - 1]  # most negative, 0, most positive
    direction = N_DIRECTIONS // 4  # one in-plane direction (45 degrees)

    # images on a 3-column grid, the two line plots on a 2-column one: share 6
    fig = plt.figure(figsize=(10.5, 10.5))
    grid = fig.add_gridspec(3, 6)
    axes = [
        [fig.add_subplot(grid[row, 2 * i : 2 * i + 2]) for i in range(3)]
        for row in range(2)
    ]
    for ax, t in zip(axes[0], shown, strict=True):
        ax.imshow(images[t], cmap="gray")
        y, x = projected[t]
        ax.add_patch(
            plt.Rectangle(
                (x - PATCH / 2, y - PATCH / 2), PATCH, PATCH, fill=False, color="C1"
            )
        )
        ax.set_title(f"tilt {TILT_ANGLES[t]:+.0f}°", fontsize=10)
    axes[0][0].set_ylabel("tilt images\n(box: off-centre patch)", fontsize=11)
    for ax, t in zip(axes[1], shown, strict=True):
        ax.imshow(patches[t], cmap="gray")
    axes[1][0].set_ylabel("windowed patches", fontsize=11)
    for ax in axes[0] + axes[1]:
        ax.set_xticks([])
        ax.set_yticks([])

    for column, (title, two_d, three_d, length) in enumerate(
        [
            ("central lines", from_images, from_volume, BOX),
            ("off-centre lines", from_patches, from_target, PATCH),
        ]
    ):
        ax = fig.add_subplot(grid[2, 3 * column : 3 * column + 3])
        frequency = torch.arange(two_d.shape[-1]) / length
        for i, t in enumerate(shown):
            ax.plot(
                frequency,
                three_d[t, direction].real.cpu(),
                lw=2.4,
                alpha=0.35,
                color=f"C{i}",
                label=f"3D, tilt {TILT_ANGLES[t]:+.0f}°",
            )
            ax.plot(
                frequency,
                two_d[t, direction].real.cpu(),
                lw=1,
                ls="--",
                color=f"C{i}",
                label=f"2D, tilt {TILT_ANGLES[t]:+.0f}°",
            )
        ax.axhline(0, lw=0.5, color="grey")
        ax.set_xlabel("spatial frequency (cycles/pixel)")
        ax.set_ylabel("Re(line)")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=7)

    fig.suptitle(
        "a 2D central line of a tilt image is a 3D central line of the volume\n"
        "along M_t^T (0, uy, ux)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()

    out = Path(__file__).parent / "lines_from_tilt_series.png"
    fig.savefig(out, dpi=130)
    print(f"\nfigure -> {out}")
    if not os.environ.get("DEMO_NO_SHOW"):
        plt.show()


if __name__ == "__main__":
    main()
