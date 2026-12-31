"""Refining the movement of each tilt image on the particles in it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_cryo_image_models import MovementGrid

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages, TiltSeries


def score_image_shifts(
    images: ParticleImages,
    predicted: torch.Tensor,
    tilt_scale: torch.Tensor,
    radius: int = 20,
) -> torch.Tensor:
    """Log-likelihood of every small shift of every image of every particle.

    One particle in one tilt says little: `refine_image_movement` adds them up. Batches
    of particles can be scored apart and joined with `torch.cat`.

    Parameters
    ----------
    images : ParticleImages
        Images of `n` particles, from `extract_particle_images`.
    predicted : torch.Tensor
        `(n, t, b, b // 2 + 1)` transforms of what the images should be, before any
        signal scale. `ttts_refine_particle_poses.predict_images` makes them.
    tilt_scale : torch.Tensor
        `(t,)` or `(n, t)` signal scale of each tilt.
    radius : int
        Largest shift along y and x, in Angstroms.

    Returns
    -------
    torch.Tensor
        `(n, t, m, m)` log-likelihoods, up to a constant, of shifts 1 Angstrom apart
        from `-radius` to `radius` along y and x.
    """
    b, device = images.box, images.dft.device
    axis = torch.arange(-radius, radius + 1, device=device).float()
    product = images.dft * predicted.conj()
    # the other columns of an rfft stand for two frequencies
    product = torch.cat([product[..., :1], 2 * product[..., 1:]], dim=-1)
    ky = torch.fft.fftfreq(b, images.pixel_spacing, device=device)
    kx = torch.arange(b // 2 + 1, device=device) / (b * images.pixel_spacing)
    y = 2 * torch.pi * axis[:, None] * ky
    x = 2 * torch.pi * axis[:, None] * kx
    along_y = torch.complex(y.cos(), y.sin()) @ product
    maps = (along_y @ torch.complex(x.cos(), x.sin()).mT).real
    return maps * tilt_scale[..., None, None]


def refine_image_movement(
    tilt_series: TiltSeries,
    positions: torch.Tensor,
    shift_scores: torch.Tensor,
    image_shape: tuple[float, float],
    grid_shape: tuple[int, int] = (3, 3),
    expected: float = 30.0,
    steps: int = 100,
) -> TiltSeries:
    """Refit a smooth movement of every tilt image from all the particles in it.

    Each tilt has a lattice of displacements that spans the image, with a cubic
    B-spline through them. That is the only freedom: a particle has no shift of its
    own, it moves with the image where it lies.

    Parameters
    ----------
    tilt_series : TiltSeries
        The alignment that the images were extracted with. It is not changed.
    positions : torch.Tensor
        `(n, 3)` zyx positions in Angstroms that the images were extracted at.
    shift_scores : torch.Tensor
        `(n, t, m, m)` from `score_image_shifts`.
    image_shape : tuple[float, float]
        `(h, w)` extent of the tilt images in Angstroms, which the lattice spans.
    grid_shape : tuple[int, int]
        Lattice points along y and x. `(1, 1)` moves every tilt image as a whole.
    expected : float
        Standard deviation in Angstroms of a Gaussian prior on the lattice points. It
        decides only where there are no particles.
    steps : int
        Gradient steps from the best common shift of each tilt.

    Returns
    -------
    TiltSeries
        A copy whose `local_shifts_2d` is a `MovementGrid`, on top of any
        `local_shifts_2d` that it had.
    """
    refined = tilt_series.copy()
    refined.local_shifts_2d = None
    projected = refined.project_points(positions)

    _n, _t, m, _ = shift_scores.shape
    radius = m // 2
    common = shift_scores.sum(dim=0).flatten(1).argmax(dim=1)
    start = torch.stack([common // m, common % m], dim=-1).float() - radius
    # the grid holds (x, y) movements, which are subtracted from positions
    nodes = -start.flip(-1)[..., None, None].repeat(1, 1, *grid_shape)
    nodes.requires_grad_()
    grid = MovementGrid(nodes, image_shape)
    maps = shift_scores.flatten(0, 1)
    optimiser = torch.optim.Adam([nodes], lr=1.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    for _ in range(steps):
        value = _interpolate(maps, (grid(projected) + radius).flatten(0, 1))
        prior = nodes.square().sum() / (2 * expected**2)
        optimiser.zero_grad()
        (prior - value.sum()).backward()
        optimiser.step()
        schedule.step()
    refined.local_shifts_2d = MovementGrid(
        nodes.detach(), image_shape, base=tilt_series.local_shifts_2d
    )
    return refined


def _interpolate(maps: torch.Tensor, yx: torch.Tensor) -> torch.Tensor:
    """Read `(n, m, m)` maps at one `(n, 2)` position each, bilinearly.

    Like `grid_sample` with border padding, which has no gradient on Metal.
    """
    m = maps.shape[-1]
    yx = yx.clamp(0, m - 1)
    low = yx.detach().floor().clamp(max=m - 2)
    y, x = (yx - low).unbind(-1)
    index = (low[:, 0] * m + low[:, 1]).long()
    corners = torch.stack([index, index + 1, index + m, index + m + 1], dim=-1)
    weights = [(1 - y) * (1 - x), (1 - y) * x, y * (1 - x), y * x]
    return (maps.flatten(1).gather(1, corners) * torch.stack(weights, dim=-1)).sum(-1)
