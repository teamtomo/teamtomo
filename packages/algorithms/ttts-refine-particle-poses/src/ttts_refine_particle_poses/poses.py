"""What every pose refinement returns."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Poses:
    """Poses of particles relative to where their images were extracted.

    Attributes
    ----------
    rotations : torch.Tensor
        `(n, 3, 3)` rotations from the reference to the tomogram, acting on zyx column
        vectors.
    offsets : torch.Tensor
        `(n, 3)` zyx displacements in Angstroms, along the axes of the tomogram. Add
        them to the positions of the particles.
    scores : torch.Tensor
        `(n,)` scores, as in `score_poses`.
    """

    rotations: torch.Tensor
    offsets: torch.Tensor
    scores: torch.Tensor

    def __len__(self) -> int:
        """Number of particles."""
        return len(self.rotations)

    def better(self, other: Poses) -> Poses:
        """Keep the pose with the higher score, for each particle.

        Parameters
        ----------
        other : Poses
            Other poses of the same particles, relative to the same positions.

        Returns
        -------
        Poses
            The better poses.
        """
        swap = other.scores > self.scores
        return Poses(
            torch.where(swap[:, None, None], other.rotations, self.rotations),
            torch.where(swap[:, None], other.offsets, self.offsets),
            torch.where(swap, other.scores, self.scores),
        )

    @staticmethod
    def cat(parts: list[Poses]) -> Poses:
        """Join the poses of sets of particles.

        Parameters
        ----------
        parts : list[Poses]
            Poses of each set, such as a batch.

        Returns
        -------
        Poses
            The poses of all of them, in order.
        """
        return Poses(
            torch.cat([p.rotations for p in parts]),
            torch.cat([p.offsets for p in parts]),
            torch.cat([p.scores for p in parts]),
        )
