"""Searching for poses on a grid: global, local and symmetry-relaxed.

A search scores every rotation of a set at every offset of a set and keeps the best pair
for each particle. The searches differ only in their rotations:

- global: any orientation, from an even grid (`search_poses_global`);
- local: small rotations of the current pose (`search_poses_local`, `local_rotations`);
- symmetry-relaxed: the same around every symmetry-related pose, for particles with a
  symmetry that is only approximate (`search_poses_local`, `relax_symmetry`).

Offsets are along the axes of the particle in its current pose, not of the tomogram.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .poses import Poses
from .scoring import MAX_NUMBERS, UPSAMPLE, score_poses

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages


def search_poses_global(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    tilt_scale: torch.Tensor,
    candidates: torch.Tensor,
    offsets: torch.Tensor,
) -> Poses:
    """Find each particle's best pose among all orientations.

    Parameters
    ----------
    images : ParticleImages
        Images of `n` particles, from `extract_particle_images`.
    reference : torch.Tensor
        From `prepare_reference`.
    rotations : torch.Tensor
        `(n, 3, 3)` current rotations. They only set the axes of `offsets`.
    tilt_scale : torch.Tensor
        `(t,)` or `(n, t)` relative signal scale of each tilt, or ones.
    candidates : torch.Tensor
        `(r, 3, 3)` zyx rotations from the reference to the tomogram, such as
        `torch_so3.uniform_grid_with_max_error`.
    offsets : torch.Tensor
        `(j, 3)` displacements in Angstroms along the particle's current z, y and x,
        from `offset_grid`.

    Returns
    -------
    Poses
        The best poses.
    """
    return _search(
        images, reference, rotations, tilt_scale, candidates, offsets, relative=False
    )


def search_poses_local(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    tilt_scale: torch.Tensor,
    candidates: torch.Tensor,
    offsets: torch.Tensor,
) -> Poses:
    """Find each particle's best pose near the current one.

    Parameters
    ----------
    images, reference, tilt_scale, offsets
        As in `search_poses_global`.
    rotations : torch.Tensor
        `(n, 3, 3)` current rotations.
    candidates : torch.Tensor
        `(r, 3, 3)` zyx rotations that turn the reference before the particle's current
        rotation does, from `local_rotations`. Pass them through `relax_symmetry` to
        search around the symmetry-related poses too.

    Returns
    -------
    Poses
        The best poses.
    """
    return _search(
        images, reference, rotations, tilt_scale, candidates, offsets, relative=True
    )


def _search(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    tilt_scale: torch.Tensor,
    candidates: torch.Tensor,
    offsets: torch.Tensor,
    relative: bool,
) -> Poses:
    n, t = images.dft.shape[:2]
    device = images.dft.device
    candidates = candidates.to(device, torch.float32)
    offsets = offsets.to(device, torch.float32)
    reach = offsets.norm(dim=-1).max().item() * UPSAMPLE
    n_map = (2 * reach / images.pixel_spacing + 5) ** 2
    part = max(1, int(MAX_NUMBERS / (n * t * max(images.box**2, n_map))))
    moves = offsets @ rotations.mT  # particle axes to tomogram axes
    each = torch.arange(n, device=device)
    best = Poses(rotations, moves[:, 0], torch.full((n,), -torch.inf, device=device))
    for some in candidates.split(part):
        tried = rotations[:, None] @ some if relative else some.expand(n, -1, -1, -1)
        score = score_poses(images, reference, tried, moves, tilt_scale)
        value, index = score.flatten(1).max(dim=1)
        r, j = index // len(offsets), index % len(offsets)
        best = best.better(Poses(tried[each, r], moves[each, j], value))
    return best
