"""Limiting which rotations of the template are searched at each position."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OrientationLimit:
    """Positions to search and, at each, the direction of an axis of the template.

    A rotation is accepted at a voxel if it brings the axis of the template to within
    `max_angle` of the voxel's direction. Rotations about that direction are free.

    Attributes
    ----------
    voxels : torch.Tensor
        `(n, 3)` distinct zyx indices in the volume.
    directions : torch.Tensor
        `(n, 3)` zyx unit vectors.
    template_axis : torch.Tensor
        `(3,)` zyx unit vector in the frame of the template.
    max_angle : float
        Largest angle in degrees between the axis and the direction. It should not be
        smaller than the angular step of the rotations: some voxels would have none.
    either_way : bool
        Whether the axis may also point against the direction.
    """

    voxels: torch.Tensor
    directions: torch.Tensor
    template_axis: torch.Tensor
    max_angle: float
    either_way: bool = True

    def to(self, device: torch.device | str) -> OrientationLimit:
        """The same limit with its tensors on a device.

        Parameters
        ----------
        device : torch.device | str
            Where to put them.
        """
        return OrientationLimit(
            self.voxels.to(device),
            self.directions.to(device, torch.float32),
            self.template_axis.to(device, torch.float32),
            self.max_angle,
            self.either_way,
        )

    def mask(self, shape: tuple[int, int, int]) -> torch.Tensor:
        """`(d, h, w)` boolean, true at the voxels.

        Parameters
        ----------
        shape : tuple[int, int, int]
            `(d, h, w)` of the volume.
        """
        out = torch.zeros(shape, dtype=torch.bool, device=self.voxels.device)
        out[tuple(self.voxels.T)] = True
        return out

    def accepts(self, directions: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
        """Which rotations are accepted for which directions, `(n, r)` boolean.

        Parameters
        ----------
        directions : torch.Tensor
            `(n, 3)` zyx unit vectors.
        axes : torch.Tensor
            `(r, 3)` axis of the template after each rotation.
        """
        cosine = directions @ axes.T
        if self.either_way:
            cosine = cosine.abs()
        return cosine >= math.cos(math.radians(self.max_angle))


def fibonacci_sphere(n: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """`(n, 3)` zyx unit vectors that cover the sphere evenly."""
    i = torch.arange(n, device=device) + 0.5
    z = 1 - 2 * i / n
    angle = i * math.pi * (3 - math.sqrt(5))
    radius = (1 - z.square()).sqrt()
    return torch.stack([z, radius * angle.sin(), radius * angle.cos()], dim=-1)
