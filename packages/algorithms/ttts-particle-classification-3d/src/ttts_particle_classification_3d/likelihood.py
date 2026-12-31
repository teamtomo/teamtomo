"""How likely the images of a particle are, given the map of each class.

The model of the image of particle ``i`` in tilt ``t``, in Fourier space, is::

    X_it = g_t T_it slice(V_k, pose) + noise

with ``V_k`` the map of its class, ``T_it`` the transfer function (CTF at the particle's
height, dose and whitening), ``g_t`` the signal scale of the tilt, and Gaussian noise
whose variance depends on the tilt and the spatial frequency. Tilts that were not
recorded are not compared, so the missing wedge cannot separate particles.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from ttts_refine_particle_poses import predict_images

if TYPE_CHECKING:
    from .batches import ParticleBatch


def class_log_likelihoods(
    batch: ParticleBatch, references: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare every particle with every class at the particle's current pose.

    Parameters
    ----------
    batch : ParticleBatch
        `n` particles. Their noise must have unit variance, see `whiten_batch`.
    references : list[torch.Tensor]
        One for each class, from `ttts_refine_particle_poses.prepare_reference`.

    Returns
    -------
    log_likelihoods, residual_power : tuple[torch.Tensor, torch.Tensor]
        `(n, k)` log-likelihoods, up to a constant of each particle, and the
        `(n, k, t, b, b // 2 + 1)` squared differences between images and predictions.
    """
    found = []
    for reference in references:
        model = predict_images(batch.images, reference, batch.rotations[:, None])[:, 0]
        model = model * batch.tilt_scale[..., None, None]
        found.append((batch.images.dft - model).abs().square())
    residual = torch.stack(found, dim=1)
    weights = residual.new_full((residual.shape[-1],), 2.0)
    weights[0] = 1.0  # the other columns stand for two frequencies each
    return -0.5 * (residual * weights).sum(dim=(-3, -2, -1)), residual


def whiten_batch(batch: ParticleBatch, noise: torch.Tensor) -> ParticleBatch:
    """Divide data and transfer function by the noise's standard deviation.

    Parameters
    ----------
    batch : ParticleBatch
        Particles to whiten.
    noise : torch.Tensor
        `(t, b // 2 + 1)` noise variance of each tilt in shells of spatial frequency.
    """
    amplitude = noise.rsqrt()[:, shells(batch.images.box, noise.device)]
    images = replace(
        batch.images,
        dft=batch.images.dft * amplitude,
        transfer=batch.images.transfer * amplitude,
    )
    return replace(batch, images=images)


def shells(box: int, device: torch.device | str) -> torch.Tensor:
    """Which shell each frequency of an rfft belongs to; the corners join the last."""
    y = torch.fft.fftfreq(box, 1 / box, device=device)[:, None]
    x = torch.arange(box // 2 + 1, device=device)
    return (y.square() + x.square()).sqrt().round().long().clamp(max=box // 2)


def noise_spectra(power: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Noise variance `(t, b // 2 + 1)` from squared residuals added up over images.

    Parameters
    ----------
    power : torch.Tensor
        `(t, b, b // 2 + 1)` sums of squared residuals.
    count : torch.Tensor
        `(t, b, b // 2 + 1)` number of images behind each sum: 0 where frequencies were
        left out. Shells without data get a variance of 1.
    """
    box = power.shape[-2]
    index = shells(box, "cpu").flatten()
    weights = torch.full((box // 2 + 1,), 2.0)
    weights[0] = 1.0
    out = []
    for p, c in zip(power.cpu(), count.cpu(), strict=True):
        total = torch.bincount(index, (p * weights).flatten(), minlength=box // 2 + 1)
        n = torch.bincount(index, (c * weights).flatten(), minlength=box // 2 + 1)
        out.append(torch.where(n > 0, total / n.clamp(min=1), 1.0))
    return torch.stack(out).float().clamp(min=1e-6).to(power.device)
