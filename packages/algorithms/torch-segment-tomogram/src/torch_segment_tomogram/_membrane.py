"""Align points on a membrane: an outward membrane normal per point.

A complex that sits in a membrane has one axis fixed by it. The normal is the
dominant eigenvector of a structure tensor (the summed outer products of the
smoothed density gradient) in a shell around the point, and it is turned to
point out of the cell: the cytoplasm is denser than the medium, so the half of
a large ball that the normal points into must be the brighter one.
"""

from __future__ import annotations

import math

import torch

from torch_segment_tomogram._resize import _gaussian_1d

SHELL = (78.0, 312.0)  # Å, inner and outer radius of the structure-tensor shell
SMOOTHING = 26.0  # Å, sigma of the Gaussian applied before the gradient
OUTWARD_RADIUS = 2500.0  # Å, ball that decides which side is outside
MEMBRANE_REACH = 150.0  # Å, a membrane segmentation is used if it comes this close


def _box(
    volume: torch.Tensor, centre: torch.Tensor, reach: int, step: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every ``step``-th value within ``reach`` of a voxel and their zyx indices."""
    low = (centre - reach).clamp(min=0)
    box = volume[
        tuple(
            slice(int(a), int(b) + reach + 1, step)
            for a, b in zip(low, centre, strict=True)
        )
    ]
    # the rest is float64 on the CPU: MPS has no float64
    box = box.float().cpu()
    grid = torch.stack(
        torch.meshgrid(*(torch.arange(n) for n in box.shape), indexing="ij"), -1
    )
    return box, grid * step + low


def _ball(
    volume: torch.Tensor, point: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Values and zyx offsets from the point of a regular subset of a ball."""
    step = max(1, int(radius / 24))
    box, index = _box(volume, point.round().long(), math.ceil(radius), step)
    offsets = (index - point).reshape(-1, 3)
    inside = offsets.norm(dim=1) <= radius
    return box.reshape(-1)[inside], offsets[inside]


def _sheet_axis(
    volume: torch.Tensor, point: torch.Tensor, pixel_spacing: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unsigned axis of the sheet at a point and its planarity."""
    sigma = SMOOTHING / pixel_spacing
    inner, outer = (r / pixel_spacing for r in SHELL)
    centre = point.round().long()
    box, index = _box(volume, centre, math.ceil(outer + 3 * sigma))
    for axis in range(3):
        box = _gaussian_1d(box, axis, sigma)
    radius = (index - centre).float().norm(dim=-1)
    in_shell = (radius >= inner) & (radius <= outer)
    gradient = torch.stack([g[in_shell] for g in torch.gradient(box)], 1).double()
    values, vectors = torch.linalg.eigh(gradient.T @ gradient)
    planarity = (values[-1] - values[-2]) / (values[-1] + 1e-12)
    return vectors[:, -1], planarity


def membrane_normals(
    tomogram: torch.Tensor,
    points: torch.Tensor,
    pixel_spacing: float,
    *,
    membrane: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Outward membrane normal at each point of a tomogram.

    Meant for the peaks of a membrane-embedded feature (``flagellar_motor``,
    ``type_iv_pilus_machine``, ``type_iv_secretion_system``, ...): with
    `relion_euler_angles` the normals become orientation priors for
    subtomogram averaging.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram, protein dark.
    points: torch.Tensor
        ``(n, 3)`` zyx points in voxels.
    pixel_spacing: float
        Isotropic pixel spacing of the tomogram in Å.
    membrane: torch.Tensor | None
        ``(d, h, w)`` probabilities of the ``membrane`` feature. Where they
        exceed 0.5 within 15 nm of a point, the axis is taken from them and
        not from the tomogram's own density.

    Returns
    -------
    normals: torch.Tensor
        ``(n, 3)`` zyx unit vectors pointing out of the cell, float32.
    planarity: torch.Tensor
        ``(n,)`` values in [0, 1]: 1 for a single flat sheet, low where no
        membrane is resolved.
    """
    points = points.detach().cpu().double().reshape(-1, 3)
    normals = torch.zeros((len(points), 3), dtype=torch.float64)
    planarity = torch.zeros(len(points), dtype=torch.float64)
    for i, point in enumerate(points):
        source = tomogram
        if membrane is not None:
            near, _ = _ball(membrane, point, MEMBRANE_REACH / pixel_spacing)
            if near.numel() and near.max() > 0.5:
                source = membrane
        axis, planarity[i] = _sheet_axis(source, point, pixel_spacing)
        values, offsets = _ball(tomogram, point, OUTWARD_RADIUS / pixel_spacing)
        side = offsets @ axis
        inward = values[side > 0].mean() < values[side < 0].mean()
        normals[i] = -axis if inward else axis
    return normals.float().to(tomogram.device), planarity.float().to(tomogram.device)


def relion_euler_angles(normals: torch.Tensor) -> torch.Tensor:
    """RELION Euler angles that put a reference's +Z axis along each normal.

    The rotation about the normal is not fixed by the membrane and is zero.

    Parameters
    ----------
    normals: torch.Tensor
        ``(n, 3)`` zyx unit vectors.

    Returns
    -------
    angles: torch.Tensor
        ``(n, 3)`` rot, tilt and psi in degrees (``rlnAngleRot``,
        ``rlnAngleTilt``, ``rlnAnglePsi``).
    """
    nz, ny, nx = normals.reshape(-1, 3).unbind(1)
    tilt = torch.rad2deg(torch.arccos(nz.clamp(-1, 1)))
    psi = torch.rad2deg(torch.atan2(ny, -nx))
    return torch.stack([torch.zeros_like(tilt), tilt, psi], 1)
