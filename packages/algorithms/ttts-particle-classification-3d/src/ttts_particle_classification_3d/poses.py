"""Poses of every particle in every class, and searching around them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from ttts_refine_particle_poses.scoring import MAX_NUMBERS, UPSAMPLE, correlate_poses

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .batches import ParticleBatch


@dataclass(frozen=True)
class PoseSearch:
    """Poses to try around the current pose of a particle.

    Attributes
    ----------
    rotations : torch.Tensor
        `(r, 3, 3)` rotations of the reference before the particle's own rotation, from
        `ttts_refine_particle_poses.local_rotations`.
    offsets : torch.Tensor
        `(j, 3)` displacements in Angstroms along the particle's axes, from
        `ttts_refine_particle_poses.offset_grid`.
    """

    rotations: torch.Tensor
    offsets: torch.Tensor


@dataclass
class ClassPoses:
    """The pose of every particle in every class.

    Attributes
    ----------
    rotations : torch.Tensor
        `(n, k, 3, 3)` rotations from the class map to the tomogram.
    offsets : torch.Tensor
        `(n, k, 3)` zyx displacements in Angstroms, along the axes of the tomogram,
        from where the images were extracted.
    """

    rotations: torch.Tensor
    offsets: torch.Tensor

    @staticmethod
    def starting(batches: Sequence[ParticleBatch], n: int, k: int) -> ClassPoses:
        """Poses that the batches were extracted at, the same in every class.

        Parameters
        ----------
        batches : Sequence[ParticleBatch]
            All particles.
        n : int
            Number of particles.
        k : int
            Number of classes.
        """
        rotations = torch.eye(3).repeat(n, k, 1, 1)
        for batch in batches:
            rotations[batch.index.cpu()] = batch.rotations[:, None].cpu().float()
        return ClassPoses(rotations, torch.zeros(n, k, 3))

    def apply(self, batch: ParticleBatch, c: int) -> ParticleBatch:
        """Give a batch its poses in one class.

        Parameters
        ----------
        batch : ParticleBatch
            Particles at the poses that their images were extracted at.
        c : int
            Which class.
        """
        index, device = batch.index.cpu(), batch.rotations.device
        return batch.moved(
            self.rotations[index, c].to(device), self.offsets[index, c].to(device)
        )


def search_class_poses(
    batch: ParticleBatch,
    reference: torch.Tensor,
    poses: ClassPoses,
    c: int,
    search: PoseSearch,
) -> torch.Tensor:
    """Try poses around the current ones in class `c`, and keep the best in `poses`.

    Returns
    -------
    torch.Tensor
        `(n,)` log-likelihood of the class averaged over the poses tried, up to a
        constant of each particle. A particle whose pose is uncertain is thus not
        assigned by the one pose that happens to fit its noise best.
    """
    images, index = batch.images, batch.index.cpu()
    device, (n, t) = images.dft.device, images.dft.shape[:2]
    rotations = poses.rotations[index, c].to(device)
    candidates = search.rotations.to(device, torch.float32)
    offsets = poses.offsets[index, c].to(device)[:, None] + (
        search.offsets.to(device, torch.float32) @ rotations.mT
    )
    reach = float(offsets.norm(dim=-1).max()) * UPSAMPLE / images.pixel_spacing
    numbers = n * t * max(images.box**2, (2 * reach + 5) ** 2)
    values = []
    for some in candidates.split(max(1, int(MAX_NUMBERS / numbers))):
        tried = rotations[:, None] @ some
        cross, power = correlate_poses(
            images, reference, tried, offsets, batch.tilt_scale
        )
        values.append(cross - 0.5 * power[..., None])
    value = torch.cat(values, dim=1).flatten(1)
    best = value.argmax(dim=1)
    r, j = best // offsets.shape[1], best % offsets.shape[1]
    each = torch.arange(n, device=device)
    poses.rotations[index, c] = (rotations @ candidates[r]).cpu()
    poses.offsets[index, c] = offsets[each, j].cpu()
    return torch.logsumexp(value, dim=1) - torch.log(torch.tensor(value.shape[1]))
