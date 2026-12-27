"""Estimate background in 2D from a power spectrum."""

from __future__ import annotations

from typing import TYPE_CHECKING

import einops
import torchvision.transforms.functional as TF
from torch_fourier_filter.dft_utils import rotational_average_dft_2d

if TYPE_CHECKING:
    import torch

# The blur has a fixed width in 1/Å, so it covers the same span of Thon rings at any
# fitting pixel size: sigma 10 and kernel 25 frequency samples on a 768 Å patch.
_REFERENCE_PATCH_ANGSTROMS = 768.0
_REFERENCE_SIGMA = 10.0
_REFERENCE_KERNEL_SIZE = 25


def estimate_background_2d(
    power_spectrum: torch.Tensor,
    image_sidelength: int | tuple[int, int],
    pixel_spacing_angstroms: float,
) -> torch.Tensor:
    """Estimate background in 2D from a power spectrum.

    Parameters
    ----------
    power_spectrum : torch.Tensor
        Power spectrum of the image, shape (H, W) for rfft (W = width//2+1).
    image_sidelength : int or (int, int)
        If int: sidelength of a square image (image_shape = (L, L)).
        If (height, width): image shape so output matches power_spectrum.
    pixel_spacing_angstroms : float
        Pixel spacing of the image in Å. The blur width is fixed in 1/Å
        (sigma 10/768 Å⁻¹), so it does not depend on the pixel size.

    Returns
    -------
    bg_estimate_2d: torch.Tensor
        Background estimate in 2D, same shape as power_spectrum.
    """
    device = power_spectrum.device
    if isinstance(image_sidelength, tuple):
        image_shape = image_sidelength
    else:
        image_shape = (image_sidelength, image_sidelength)

    raps_2d, _ = rotational_average_dft_2d(
        dft=power_spectrum.cpu(),
        image_shape=image_shape,
        rfft=True,
        fftshifted=False,
        return_1d_average=False,
    )
    raps_2d = raps_2d.to(device)
    raps_2d[0, 0] = 0
    raps_2d = einops.rearrange(raps_2d, "h w -> 1 1 h w")

    # one frequency sample is 1 / extent Å⁻¹; min dimension for non-square patches
    samples_per_reference = (
        min(image_shape) * pixel_spacing_angstroms / _REFERENCE_PATCH_ANGSTROMS
    )
    kernel_size = int(_REFERENCE_KERNEL_SIZE * samples_per_reference)
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    sigma = _REFERENCE_SIGMA * samples_per_reference

    bg_estimate_2d = TF.gaussian_blur(raps_2d, kernel_size=kernel_size, sigma=sigma)
    bg_estimate_2d = einops.rearrange(bg_estimate_2d, "1 1 h w -> h w")
    return bg_estimate_2d
