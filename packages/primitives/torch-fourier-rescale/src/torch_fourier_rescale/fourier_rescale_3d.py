"""Rescale 3D volumes between voxel spacings in Fourier space."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .fourier_rescale_nd import fourier_rescale_nd, fourier_rescale_rfft_nd

if TYPE_CHECKING:
    import torch


def fourier_rescale_3d(
    image: torch.Tensor,
    source_spacing: float | tuple[float, float, float] | None = None,
    target_spacing: float | tuple[float, float, float] | None = None,
    target_shape: tuple[int, int, int] | None = None,
    preserve_mean: bool = True,
) -> tuple[torch.Tensor, tuple[float, float, float]]:
    """Rescale 3D image(s) between physical pixel/voxel spacings in Fourier space.

    Rescaling is performed by either cropping or padding the
    discrete Fourier transform (DFT).

    Parameters
    ----------
    image: torch.Tensor
        `(..., d, h, w)` array of image data
    source_spacing: float | tuple[float, float, float] | None
        Pixel spacing in the input image. Required if target_spacing is specified.
        If None when target_shape is specified, assumes uniform spacing of 1.0.
    target_spacing: float | tuple[float, float, float] | None
        Pixel spacing in the output image. Mutually exclusive with target_shape.
    target_shape: tuple[int, int, int] | None
        Target spatial dimensions (depth, height, width) for the output image.
        Mutually exclusive with target_spacing.
    preserve_mean: bool = True
        Ensure that the mean (DC component) of the array is preserved after rescaling.

    Returns
    -------
    rescaled_image, (new_spacing_d, new_spacing_h, new_spacing_w)
    """
    rescaled, (d, h, w) = fourier_rescale_nd(
        image, 3, source_spacing, target_spacing, target_shape, preserve_mean
    )
    new_spacing: tuple[float, float, float] = (d, h, w)
    return rescaled, new_spacing


def fourier_rescale_rfft_3d(
    dft: torch.Tensor,
    image_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
    fftshift: bool = True,
) -> torch.Tensor:
    """Rescale a 3D rfft by padding or cropping to achieve target shape.

    Parameters
    ----------
    dft : torch.Tensor
        The result of fftshift(rfft(volume, dim=(-3, -2, -1)), dim=(-3, -2)).
    image_shape : tuple[int, int, int]
        Original image shape (d, h, w)
    target_shape : tuple[int, int, int]
        Target image shape (d, h, w)
    fftshift : bool
        Whether ``dft`` has its zero frequency in the centre of dims (-3, -2), as
        above. If False, it is at index 0, as ``torch.fft.rfftn`` returns it, and
        so is the result's. Either way the DFT is cropped or padded in place,
        without shifting it.

    Returns
    -------
    torch.Tensor
        The rescaled DFT, which is the rfft of a real image: an even target
        dimension's Nyquist frequency is its own negative, so where both of its
        signs are stored they are averaged. It is a new tensor, or ``dft`` itself
        if the shape does not change.
    """
    return fourier_rescale_rfft_nd(dft, image_shape, target_shape, fftshift)
