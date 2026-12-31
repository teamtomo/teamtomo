"""Scoring poses against tilt images.

For white noise of unit variance the log-likelihood of a pose, with the particle's
signal scale fitted by least squares, is half the square of::

    score = sum_t g_t Re<X_t, M_t> / sqrt(sum_t g_t^2 |M_t|^2)

with ``X_t`` the data, ``M_t`` the reference projected with the pose and multiplied by
the tilt's transfer function, and ``g_t`` the relative signal scale of the tilts. The
score is a signal-to-noise ratio: it has unit variance for a wrong reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_fourier_slice import extract_central_slices_rfft_3d

from . import _kernels
from .model import crop_reference, hermitian_weights

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages

# Correlation maps are sampled this many times per pixel. Interpolation lowers every
# value between the samples but not at them, and zero offset is always a sample: maps
# sampled too coarsely hold particles at the positions they start from.
UPSAMPLE = 6
# poses are scored in parts whose largest array has at most this many numbers
MAX_NUMBERS = 2**25


def score_poses(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    offsets: torch.Tensor,
    tilt_scale: torch.Tensor,
) -> torch.Tensor:
    """Score every rotation at every offset.

    Parameters
    ----------
    images : ParticleImages
        Images of `n` particles.
    reference : torch.Tensor
        From `prepare_reference`.
    rotations : torch.Tensor
        `(n, r, 3, 3)` zyx rotations from the reference to the tomogram.
    offsets : torch.Tensor
        `(j, 3)`, or `(n, j, 3)` for offsets of each particle's own: zyx displacements
        of the particle in Å, in the tomogram frame.
    tilt_scale : torch.Tensor
        `(n, t)` or `(t,)` relative signal scale of each tilt.

    Returns
    -------
    torch.Tensor
        `(n, r, j)` scores.
    """
    cross, power = correlate_poses(images, reference, rotations, offsets, tilt_scale)
    return cross / power.sqrt().clamp(min=1e-12)[..., None]


def correlate_poses(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    offsets: torch.Tensor,
    tilt_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerator `(n, r, j)` and squared denominator `(n, r)` of `score_poses`."""
    scale = tilt_scale.expand(images.dft.shape[:2])
    offsets = offsets.expand(len(rotations), -1, -1)
    mojo = _kernels if _kernels.use_mojo(images.dft.device) else None
    poses = (images.projections[None, None] @ rotations[:, :, None]).mT
    volume = crop_reference(reference, images.box)
    product, power = (mojo.correlate if mojo else correlate)(
        volume, poses, images.dft, images.transfer, scale
    )
    maps, centre = correlation_maps(images, product, offsets)
    yx = offset_coordinates(images, offsets) + centre
    return (mojo.sample_over_tilts if mojo else sample_over_tilts)(maps, yx), power


def correlate(
    reference: torch.Tensor,
    poses: torch.Tensor,
    dft: torch.Tensor,
    transfer: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Correlate images with projections of the reference seen through each tilt.

    Parameters
    ----------
    reference : torch.Tensor
        `(d, d, d // 2 + 1)` transform, padded from the images' side `b`.
    poses : torch.Tensor
        `(n, r, t, 3, 3)` zyx rotations from image to reference.
    dft, transfer : torch.Tensor
        `(n, t, b, b // 2 + 1)`, as in `ParticleImages`.
    scale : torch.Tensor
        `(n, t)` signal scales.

    Returns
    -------
    product, power : tuple[torch.Tensor, torch.Tensor]
        `(n, r, t, b, b // 2 + 1)` data times conjugate model, and the `(n, r)`
        power of the model. Both count every frequency of the full transform.
    """
    b = dft.shape[-2]
    slices = extract_central_slices_rfft_3d(
        reference, poses.reshape(-1, 3, 3), output_shape=(b, b)
    ).view(*poses.shape[:3], b, b // 2 + 1)
    model = slices * (transfer * scale[..., None, None])[:, None]
    weights = hermitian_weights(b, dft.device)
    power = (model.abs().square() * weights).sum(dim=(-3, -2, -1))
    return dft[:, None] * model.conj() * weights, power


def correlation_maps(
    images: ParticleImages, product: torch.Tensor, offsets: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Correlation `(n, r, t, m, m)` against in-plane shifts that cover `offsets`.

    Each map is a DFT evaluated only at the `m` finely spaced shifts per axis that are
    needed. The second value returned is the index of zero shift.
    """
    b, device = images.box, product.device
    reach = offsets.norm(dim=-1).max().item() / images.pixel_spacing * UPSAMPLE
    centre = int(reach) + 2  # and the margin of the cubic
    shift = torch.arange(-centre, centre + 1, device=device) / UPSAMPLE
    ky = torch.fft.fftfreq(b, device=device)
    kx = torch.arange(b // 2 + 1, device=device) / b
    y = 2 * torch.pi * shift[:, None] * ky
    x = 2 * torch.pi * kx[:, None] * shift
    along_y = torch.complex(y.cos(), y.sin()) @ product
    maps = along_y.real @ x.cos() - along_y.imag @ x.sin()
    return maps, centre


def offset_coordinates(images: ParticleImages, offsets: torch.Tensor) -> torch.Tensor:
    """In-plane shift `(n, j, t, 2)` of `(n, j, 3)` offsets, in samples of the maps."""
    yx = torch.einsum("tij,nkj->nkti", images.projections[:, 1:], offsets)
    return yx / images.pixel_spacing * UPSAMPLE


def sample_over_tilts(maps: torch.Tensor, yx: torch.Tensor) -> torch.Tensor:
    """Sum `(n, r, t, m, m)` maps over tilts, read at `(n, j, t, 2)`: `(n, r, j)`."""
    n, r, t, m, _ = maps.shape
    maps = maps.reshape(n, r, t * m * m)
    low = yx.floor()
    wy, wx = _cubic_weights(yx - low).unbind(dim=-2)
    low = low.long() - 1
    tilt = torch.arange(t, device=yx.device) * m * m
    total = maps.new_zeros(n, r, yx.shape[1])
    for i in range(4):
        for j in range(4):
            index = tilt + (low[..., 0] + i) * m + low[..., 1] + j
            index = index.flatten(1)[:, None].expand(-1, r, -1)
            values = maps.gather(2, index).view(n, r, -1, t)
            total += (values * (wy[..., i] * wx[..., j])[:, None]).sum(dim=-1)
    return total


def _cubic_weights(f: torch.Tensor) -> torch.Tensor:
    """Catmull-Rom weights `(..., 4)` of the samples at -1, 0, 1 and 2."""
    return torch.stack(
        [
            ((2 - f) * f - 1) * f / 2,
            ((3 * f - 5) * f * f + 2) / 2,
            ((4 - 3 * f) * f + 1) * f / 2,
            (f - 1) * f * f / 2,
        ],
        dim=-1,
    )
