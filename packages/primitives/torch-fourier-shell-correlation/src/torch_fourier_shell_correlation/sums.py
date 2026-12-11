"""Accumulable Fourier ring/shell correlation sums and directional FSC."""

from dataclasses import dataclass

import torch

from .fsc import _fourier_shell_sums
from .utils import _correlation_from_shell_sums


@dataclass
class FSCSums:
    """Per-shell sums from which an FRC/FSC curve is computed.

    ``FSC = cross / sqrt(power_a * power_b)`` per shell. Sums from different batches
    add with ``+``, so the FSC of many pairs pooled this way weights each pair by its
    power in every shell, as if all pairs were one large pair of images.

    Attributes
    ----------
    cross: torch.Tensor
        ``(n_shells, )`` per-shell sum of ``Re(F_a conj(F_b))``.
    power_a: torch.Tensor
        ``(n_shells, )`` per-shell sum of ``|F_a|^2``.
    power_b: torch.Tensor
        ``(n_shells, )`` per-shell sum of ``|F_b|^2``.
    """

    cross: torch.Tensor
    power_a: torch.Tensor
    power_b: torch.Tensor

    def __add__(self, other: "FSCSums") -> "FSCSums":
        """Elementwise sum of two sets of per-shell sums."""
        return FSCSums(
            cross=self.cross + other.cross,
            power_a=self.power_a + other.power_a,
            power_b=self.power_b + other.power_b,
        )


def fsc_sums(
    a: torch.Tensor,
    b: torch.Tensor,
    ndim: int = 3,
    weight: torch.Tensor | None = None,
) -> FSCSums:
    """Per-shell FRC/FSC sums of two (batches of) images, pooled over the batch.

    Shell binning is identical to :func:`fourier_ring_correlation` and
    :func:`fourier_shell_correlation`, so for a single pair of images
    ``fsc_from_sums(fsc_sums(a, b))`` equals ``fourier_shell_correlation(a, b)``.

    Parameters
    ----------
    a: torch.Tensor
        ``(..., d, h, w)`` or ``(..., h, w)`` real images.
    b: torch.Tensor
        Real images with the same spatial shape as ``a``, batch dimensions broadcast.
    ndim: int
        Number of spatial dimensions, 2 (rings) or 3 (shells).
    weight: torch.Tensor | None
        Optional non-negative per-Fourier-component weight (or boolean mask) in rfft
        layout, shape ``(d, h, w // 2 + 1)`` or ``(h, w // 2 + 1)``, not fftshifted.
        Each component's contribution to every sum is multiplied by its weight.

    Returns
    -------
    sums: FSCSums
        Sums of shape ``(n_shells, )``, summed over all batch dimensions.
    """
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}.")
    if a.ndim < ndim or b.ndim < ndim:
        raise ValueError(f"Input tensors must have at least {ndim} dimensions.")
    if a.shape[-ndim:] != b.shape[-ndim:]:
        raise ValueError(
            f"Spatial dimensions must match: a.shape[-{ndim}:] = {a.shape[-ndim:]} "
            f"vs b.shape[-{ndim}:] = {b.shape[-ndim:]}"
        )
    dims = tuple(range(-ndim, 0))
    a_fft = torch.fft.rfftn(a, dim=dims)
    b_fft = torch.fft.rfftn(b, dim=dims)
    sums = _fourier_shell_sums(a_fft, b_fft, a.shape[-ndim:], weight=weight)
    sums = sums.reshape(-1, *sums.shape[-2:]).sum(dim=0)  # (3, n_shells)
    return FSCSums(cross=sums[0], power_a=sums[1], power_b=sums[2])


def fsc_from_sums(sums: FSCSums) -> torch.Tensor:
    """FRC/FSC curve from (accumulated) per-shell sums.

    Parameters
    ----------
    sums: FSCSums
        Sums from :func:`fsc_sums`, possibly added over many batches.

    Returns
    -------
    fsc: torch.Tensor
        ``(n_shells, )`` correlation per shell. The DC shell is 1 and shells with no
        power in either input are 0, as in :func:`fourier_shell_correlation`.
    """
    return _correlation_from_shell_sums(sums.cross, sums.power_a, sums.power_b)


def directional_fsc(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor,
    ndim: int = 3,
) -> torch.Tensor:
    """FRC/FSC restricted to Fourier components selected by a direction weight/mask.

    Equivalent to ``fsc_from_sums(fsc_sums(a, b, ndim=ndim, weight=weight))``: each
    shell only correlates the components with non-zero ``weight``, e.g. directions
    measured in a tilt series versus those in the missing wedge. Sums are pooled over
    batch dimensions; use :func:`fsc_sums` to accumulate across batches.

    Parameters
    ----------
    a: torch.Tensor
        ``(..., d, h, w)`` or ``(..., h, w)`` real images.
    b: torch.Tensor
        Real images with the same spatial shape as ``a``, batch dimensions broadcast.
    weight: torch.Tensor
        Non-negative per-Fourier-component weight (or boolean mask) in rfft layout,
        shape ``(d, h, w // 2 + 1)`` or ``(h, w // 2 + 1)``, not fftshifted.
    ndim: int
        Number of spatial dimensions, 2 (rings) or 3 (shells).

    Returns
    -------
    fsc: torch.Tensor
        ``(n_shells, )`` correlation per shell.

    Examples
    --------
    FSC inside and outside a missing wedge around the z axis, for a single-axis tilt
    series about the y axis with tilts up to ±60°. A Fourier direction ``(kz, ky, kx)``
    is missing when it lies within 30° of the z axis in the zx plane:

    >>> from torch_grid_utils import fftfreq_grid
    >>> k = fftfreq_grid((64, 64, 64), rfft=True)  # (64, 64, 33, 3) zyx
    >>> kz, kx = k[..., 0], k[..., 2]
    >>> missing = kz.abs() * torch.tan(torch.deg2rad(torch.tensor(30.0))) > kx.abs()
    >>> fsc_missing = directional_fsc(half1, half2, weight=missing)
    >>> fsc_measured = directional_fsc(half1, half2, weight=~missing)
    """
    return fsc_from_sums(fsc_sums(a, b, ndim=ndim, weight=weight))
