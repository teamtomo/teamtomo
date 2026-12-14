"""Membrane geometry from a probability map: midsurface offset, normal, label.

A membrane segmentation is a slab a few voxels thick. Smoothed with a Gaussian
of width sigma, a thin slab becomes a ridge whose cross-section is close to a
Gaussian, so its log is close to a parabola along the normal:

    log p(x + s n) ~ c - s^2 / (2 sigma_eff^2)

The normal n is the eigenvector of the Hessian of log p with the most
negative eigenvalue lam, and one Newton step gives the offset of x from the
ridge (the midsurface) along n:  s = (grad log p . n) / lam, with the
midsurface at x - s n.  This is local
(no skeletonisation, no nearest-neighbour search) and holds out to a few
sigma from the midsurface, which covers the membrane band we model.

The sign of (s, n) is arbitrary per voxel, but the vector s * n (midsurface
-> voxel) is not, so a displacement u of the midsurface changes the offset to
s - n . u whatever the sign.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MembraneGeometry:
    """Voxels in the membrane band of a (d, h, w) volume.

    Attributes
    ----------
    voxels: torch.Tensor
        `(n, 3)` long zyx indices of band voxels.
    offset: torch.Tensor
        `(n,)` signed distance from the midsurface along `normal`, in voxels.
    normal: torch.Tensor
        `(n, 3)` unit normal (zyx) of the midsurface; sign arbitrary.
    label: torch.Tensor
        `(n,)` long membrane index in `[0, n_membranes)`.
    n_membranes: int
        Number of membranes (connected components of the mask).
    shape: tuple[int, int, int]
        Shape of the volume the voxels index into.
    """

    voxels: torch.Tensor
    offset: torch.Tensor
    normal: torch.Tensor
    label: torch.Tensor
    n_membranes: int
    shape: tuple[int, int, int]


def _gaussian_blur_3d(volume: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(3 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, device=volume.device, dtype=volume.dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    # separable conv1d along each axis: conv3d on MPS silently returns wrong
    # values for volumes of a few hundred voxels per side (torch 2.10)
    out = volume
    for dim in range(3):
        moved = out.movedim(dim, -1)
        rows = moved.reshape(-1, 1, moved.shape[-1])
        rows = F.conv1d(
            F.pad(rows, (radius, radius), mode="replicate"), kernel[None, None]
        )
        out = rows.view(moved.shape).movedim(-1, dim)
    return out.contiguous()


def _smallest_eigenvector(hessian: torch.Tensor, init: torch.Tensor) -> torch.Tensor:
    """Eigenvector of the most negative eigenvalue of (n, 3, 3) symmetric matrices.

    Power iteration on (c I - H), with c a Gershgorin bound on the spectrum, so
    it runs on any device (torch.linalg.eigh is not available on MPS).
    """
    c = hessian.abs().sum(dim=-1).amax(dim=-1)[:, None, None]
    shifted = c * torch.eye(3, device=hessian.device) - hessian
    v = F.normalize(init + 1e-3, dim=-1)
    for _ in range(30):
        v = F.normalize((shifted @ v[..., None])[..., 0], dim=-1)
    return v


def membrane_geometry(
    probabilities: torch.Tensor,
    sigma: float = 2.5,
    band_halfwidth: float = 7.0,
    mask_threshold: float = 0.5,
    min_membrane_voxels: int = 2000,
) -> MembraneGeometry:
    """Find the membrane band, midsurface offsets and normals.

    Parameters
    ----------
    probabilities: torch.Tensor
        `(d, h, w)` membrane probabilities in [0, 1].
    sigma: float
        Width of the Gaussian smoothing, in voxels. It should be at least
        about half the thickness of the segmented slab.
    band_halfwidth: float
        Voxels with `|offset| <= band_halfwidth` are kept.
    mask_threshold: float
        Threshold of `probabilities` that defines the membranes; each
        connected component of the mask is one membrane.
    min_membrane_voxels: int
        Connected components smaller than this are dropped.

    Returns
    -------
    geometry: MembraneGeometry
    """
    from scipy import ndimage

    device = probabilities.device
    shape = tuple(probabilities.shape)
    probabilities = probabilities.float()

    # one membrane per connected component of the mask (scipy, on the CPU)
    mask = (probabilities > mask_threshold).cpu().numpy()
    labels_np, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels_np.ravel(), minlength=n + 1)
    keep = sizes >= min_membrane_voxels
    keep[0] = False
    relabel = np.full(n + 1, -1, dtype=np.int64)
    relabel[keep] = np.arange(keep.sum())
    labels = torch.as_tensor(relabel[labels_np], device=device)
    n_membranes = int(keep.sum())

    # log of the smoothed probabilities; candidates are voxels near a ridge
    smoothed = _gaussian_blur_3d(probabilities, sigma)
    log_p = torch.log(smoothed.clamp_min(1e-6))
    peak = smoothed.amax()
    floor = 0.5 * peak * float(np.exp(-0.5 * (band_halfwidth / sigma) ** 2))
    candidate = smoothed > floor
    candidate[[0, -1]] = False
    candidate[:, [0, -1]] = False
    candidate[:, :, [0, -1]] = False
    zyx = torch.nonzero(candidate)

    # gradient and Hessian of log p by central differences at the candidates
    flat = log_p.flatten()
    strides = torch.tensor([shape[1] * shape[2], shape[2], 1], device=device)
    base = zyx @ strides

    def at(offset: tuple[int, int, int]) -> torch.Tensor:
        return flat[base + int(np.dot(offset, strides.cpu().numpy()))]

    eye = np.eye(3, dtype=int)
    centre = at((0, 0, 0))
    grad = torch.stack([(at(eye[i]) - at(-eye[i])) / 2 for i in range(3)], dim=-1)
    hessian = torch.empty((len(zyx), 3, 3), device=device)
    for i in range(3):
        hessian[:, i, i] = at(eye[i]) - 2 * centre + at(-eye[i])
        for j in range(i + 1, 3):
            hij = (
                at(eye[i] + eye[j])
                - at(eye[i] - eye[j])
                - at(-eye[i] + eye[j])
                + at(-eye[i] - eye[j])
            ) / 4
            hessian[:, i, j] = hessian[:, j, i] = hij

    normal = _smallest_eigenvector(hessian, init=grad)
    curvature = torch.einsum("ni,nij,nj->n", normal, hessian, normal)
    offset = (grad * normal).sum(-1) / curvature.clamp_max(-1e-6)

    # each band voxel belongs to the membrane of the nearest mask voxel along
    # its normal: look the label up at the midsurface point x - s n
    midsurface = (zyx.float() - offset[:, None] * normal).round().long()
    for i, n_i in enumerate(shape):
        midsurface[:, i] = midsurface[:, i].clamp(0, n_i - 1)
    label = labels[midsurface[:, 0], midsurface[:, 1], midsurface[:, 2]]

    keep_voxel = (
        (offset.abs() <= band_halfwidth)
        & (curvature < -0.25 / (4 * sigma) ** 2)
        & (label >= 0)
    )
    return MembraneGeometry(
        voxels=zyx[keep_voxel],
        offset=offset[keep_voxel],
        normal=normal[keep_voxel],
        label=label[keep_voxel],
        n_membranes=n_membranes,
        shape=shape,  # type: ignore[arg-type]
    )
