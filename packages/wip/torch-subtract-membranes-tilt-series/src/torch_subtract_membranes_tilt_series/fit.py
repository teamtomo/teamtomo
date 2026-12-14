"""Fit projected membrane models to tilt images: per-tilt radial transfer."""

import torch


def radial_shells(
    image_shape: tuple[int, int], n_shells: int, device: torch.device
) -> torch.Tensor:
    """`(h, w // 2 + 1)` shell index of each rfft2 coefficient, by |k|."""
    h, w = image_shape
    ky = torch.fft.fftfreq(h, device=device)[:, None]
    kx = torch.fft.rfftfreq(w, device=device)[None, :]
    k = torch.sqrt(ky**2 + kx**2)
    return (k / 0.5 * n_shells).long().clamp(max=n_shells - 1)


def fit_transfer(
    images_rfft: torch.Tensor,
    projections_rfft: torch.Tensor,
    shells: torch.Tensor,
    n_shells: int,
    regularisation: float = 1e-3,
) -> torch.Tensor:
    """Per-tilt, per-shell least-squares transfer T from projection to image.

    T_t(s) = Re(sum_k I P*) / (sum_k |P|^2 + eps), summed over the rfft2
    coefficients in shell s. It absorbs CTF, dose filtering and scale. With
    `n_shells=1` it is a single (signed) scale per tilt.

    Parameters
    ----------
    images_rfft: torch.Tensor
        `(t, h, w // 2 + 1)` rfft2 of the tilt images.
    projections_rfft: torch.Tensor
        `(t, h, w // 2 + 1)` rfft2 of the projected model.
    shells: torch.Tensor
        `(h, w // 2 + 1)` shell index of each coefficient.
    n_shells: int
        Number of shells.
    regularisation: float
        eps, relative to the mean power of the projection per shell.

    Returns
    -------
    transfer: torch.Tensor
        `(t, n_shells)` transfer per tilt and shell.
    """
    t = images_rfft.shape[0]
    flat_shells = shells.flatten().expand(t, -1)
    cross = (images_rfft * projections_rfft.conj()).real.flatten(1)
    power = projections_rfft.abs().square().flatten(1)
    zeros = torch.zeros(t, n_shells, device=images_rfft.device)
    numerator = zeros.scatter_add(1, flat_shells, cross)
    denominator = zeros.scatter_add(1, flat_shells, power)
    eps = regularisation * denominator.mean(-1, keepdim=True)
    return numerator / (denominator + eps)


def apply_transfer(
    projections_rfft: torch.Tensor, transfer: torch.Tensor, shells: torch.Tensor
) -> torch.Tensor:
    """Multiply each tilt's rfft2 by its per-shell transfer."""
    return projections_rfft * transfer[:, shells]
