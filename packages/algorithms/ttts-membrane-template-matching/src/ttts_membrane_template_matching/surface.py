"""Where to search along a segmented membrane, and which way it faces there."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from scipy import ndimage
from ttts_template_matching import OrientationLimit


def membrane_orientation_limit(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    max_tilt: float = 45.0,
    max_offset: float = 30.0,
    smoothing: float = 30.0,
    threshold: float = 0.5,
    min_area: float = 1e5,
    either_way: bool = True,
) -> OrientationLimit:
    """Positions near the middle of a membrane, each with the membrane's normal.

    A segmented membrane is a slab. Smoothed, it becomes a ridge, and the logarithm of
    a ridge is close to a parabola across it. Its curvature gives the normal and its
    slope the distance to the middle, at each voxel by itself.

    Parameters
    ----------
    probabilities : torch.Tensor
        `(d, h, w)` membrane probabilities or mask, such as
        `torch_segment_tomogram.predict_probabilities(..., feature="membrane")`, on the
        voxels that will be searched.
    pixel_spacing : float
        Angstroms per voxel.
    max_tilt : float
        Largest angle in degrees between the template's membrane normal and the local
        one. It allows for tilted particles and for errors of the normal, which are
        larger where the membrane is strongly curved.
    max_offset : float
        Largest distance in Angstroms from the middle of the membrane.
    smoothing : float
        Standard deviation in Angstroms of the smoothing.
    threshold : float
        Voxels above this probability are membrane.
    min_area : float
        Connected membranes of a smaller area, in square Angstroms, are left out.
    either_way : bool
        Whether the protein may point to either side of the membrane. The segmentation
        does not tell the sides apart.

    Returns
    -------
    OrientationLimit
        For `ttts_template_matching.match_template`, with the template's normal along z.
    """
    sigma = smoothing / pixel_spacing
    labels = _membranes(probabilities > threshold, min_area, pixel_spacing)
    log_p = _blur(probabilities.float(), sigma).clamp_min(1e-6).log()
    # beyond this from the ridge there is nothing to keep
    near = _dilate(labels, math.ceil(max_offset / pixel_spacing))
    near[[0, -1]] = near[:, [0, -1]] = near[:, :, [0, -1]] = False
    voxels = near.nonzero()

    gradient, hessian = _derivatives(log_p, voxels)
    normals = _most_negative_eigenvector(hessian, gradient)
    curvature = torch.einsum("ni,nij,nj->n", normals, hessian, normals)
    offset = (gradient * normals).sum(dim=-1) / curvature.clamp_max(-1e-6)

    # the middle of the membrane that a voxel belongs to must be segmented itself
    middle = (voxels - offset[:, None] * normals).round().long()
    size = torch.tensor(probabilities.shape, device=middle.device)
    middle = middle.clamp(min=torch.zeros_like(size), max=size - 1)
    keep = (
        (offset.abs() * pixel_spacing <= max_offset)
        & (curvature < 0)
        & labels[tuple(middle.T)]
    )
    return OrientationLimit(
        voxels=voxels[keep],
        directions=normals[keep],
        template_axis=torch.tensor([1.0, 0.0, 0.0], device=normals.device),
        max_angle=max_tilt,
        either_way=either_way,
    )


def _membranes(
    mask: torch.Tensor, min_area: float, pixel_spacing: float
) -> torch.Tensor:
    """The mask without its small connected parts."""
    labels, n = ndimage.label(mask.cpu().numpy(), structure=torch.ones(3, 3, 3).numpy())
    labels = torch.from_numpy(labels).long()
    # a segmented bilayer is about 40 Angstroms thick
    min_voxels = min_area * 40 / pixel_spacing**3
    large = torch.bincount(labels.flatten(), minlength=n + 1) >= min_voxels
    large[0] = False
    return large[labels].to(mask.device)


def _blur(volume: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = math.ceil(3 * sigma)
    x = torch.arange(-radius, radius + 1, device=volume.device) / sigma
    kernel = torch.exp(-0.5 * x.square())
    kernel = (kernel / kernel.sum())[None, None]
    # one axis at a time: conv3d on Metal returns wrong values for large volumes
    for dim in range(3):
        moved = volume.movedim(dim, -1)
        rows = moved.reshape(-1, 1, moved.shape[-1])
        rows = F.conv1d(F.pad(rows, (radius, radius), mode="replicate"), kernel)
        volume = rows.view(moved.shape).movedim(-1, dim)
    return volume.contiguous()


def _dilate(mask: torch.Tensor, reach: int) -> torch.Tensor:
    """True within a cube of `reach` voxels to each side, one axis at a time."""
    out = mask.float()[None, None]
    for dim in range(3):
        kernel, padding = [1, 1, 1], [0, 0, 0]
        kernel[dim], padding[dim] = 2 * reach + 1, reach
        out = F.max_pool3d(out, kernel, stride=1, padding=padding)
    return out[0, 0] > 0


def _derivatives(
    volume: torch.Tensor, voxels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients `(n, 3)` and Hessians `(n, 3, 3)` at voxels, by central differences."""
    _, h, w = volume.shape
    strides = (h * w, w, 1)
    flat = volume.flatten()
    base = (voxels * torch.tensor(strides, device=voxels.device)).sum(dim=-1)
    gradient = torch.stack([(flat[base + s] - flat[base - s]) / 2 for s in strides], -1)
    hessian = flat.new_empty(len(voxels), 3, 3)
    for i, a in enumerate(strides):
        hessian[:, i, i] = flat[base + a] - 2 * flat[base] + flat[base - a]
        for j, b in enumerate(strides[:i]):
            mixed = flat[base + a + b] - flat[base + a - b]
            mixed = mixed - flat[base - a + b] + flat[base - a - b]
            hessian[:, i, j] = hessian[:, j, i] = mixed / 4
    return gradient, hessian


def _most_negative_eigenvector(
    matrices: torch.Tensor, initial: torch.Tensor
) -> torch.Tensor:
    """By power iteration, as Metal has no eigendecomposition."""
    bound = matrices.abs().sum(dim=-1).amax(dim=-1)[:, None, None]
    shifted = bound * torch.eye(3, device=matrices.device) - matrices
    vector = F.normalize(initial + 1e-3 * initial.norm(dim=-1, keepdim=True) + 1e-9)
    for _ in range(30):
        vector = F.normalize((shifted @ vector[..., None])[..., 0])
    return vector
