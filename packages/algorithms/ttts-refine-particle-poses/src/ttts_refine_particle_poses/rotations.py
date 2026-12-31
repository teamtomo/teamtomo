"""Sets of rotations and offsets to search."""

from __future__ import annotations

import torch
from torch_so3 import point_group_operators


def offset_grid(
    radius: float | tuple[float, float, float], step: float
) -> torch.Tensor:
    """Evenly spaced points in a ball or an ellipsoid about the origin.

    Parameters
    ----------
    radius : float | tuple[float, float, float]
        Radius of the ball, or half-lengths of the ellipsoid along the first, second and
        third axis: z, y and x for offsets. A radius of 0 keeps that coordinate at 0.
    step : float
        Spacing of the points along each axis, in the unit of `radius`.

    Returns
    -------
    torch.Tensor
        `(n, 3)` points, the origin among them.
    """
    if isinstance(radius, (int, float)):
        radius = (radius, radius, radius)
    axes = [torch.arange(-(n := int(r / step + 1e-6)), n + 1) * step for r in radius]
    points = torch.cartesian_prod(*axes).float()
    size = torch.tensor(radius).clamp(min=1e-6)
    return points[(points / size).norm(dim=-1) <= 1 + 1e-4]


def local_rotations(radius: float, step: float) -> torch.Tensor:
    """Rotations by small angles about any axis.

    Parameters
    ----------
    radius : float
        Largest angle in degrees.
    step : float
        Angle between neighbouring rotations in degrees.

    Returns
    -------
    torch.Tensor
        `(r, 3, 3)` zyx rotations, the identity among them.
    """
    return rotation_from_vector(offset_grid(radius, step))


def relax_symmetry(rotations: torch.Tensor, symmetry: str) -> torch.Tensor:
    """Repeat a set of local rotations around every symmetry-related pose.

    Parameters
    ----------
    rotations : torch.Tensor
        `(r, 3, 3)` zyx rotations, from `local_rotations`.
    symmetry : str
        Point group of the reference, such as `"C4"` or `"D2"`, with its axes as in
        `torch_so3.point_group_operators`: the main one is z.

    Returns
    -------
    rotations : torch.Tensor
        `(k r, 3, 3)` rotations for the `k` members of the group.
    """
    operators = point_group_operators(symmetry).to(rotations)
    return (operators[:, None] @ rotations).flatten(0, 1)


def rotation_from_vector(vector: torch.Tensor) -> torch.Tensor:
    """Rotation matrices from rotation vectors.

    Parameters
    ----------
    vector : torch.Tensor
        `(..., 3)` xyz vectors along the axis, as long as the angle in degrees.

    Returns
    -------
    torch.Tensor
        `(..., 3, 3)` active rotations of zyx column vectors.
    """
    x, y, z = torch.deg2rad(vector).unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1)
    cross = cross.unflatten(-1, (3, 3))
    # Rodrigues' formula; the small constant keeps the gradient finite at no rotation
    angle = (x**2 + y**2 + z**2 + 1e-12).sqrt()[..., None, None] / torch.pi
    first, second = torch.sinc(angle), torch.sinc(angle / 2) ** 2 / 2
    eye = torch.eye(3, dtype=cross.dtype, device=cross.device)
    return (eye + first * cross + second * cross @ cross).flip((-2, -1))
