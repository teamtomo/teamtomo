"""Rescale 3D volumes between voxel spacings in Fourier space."""

from __future__ import annotations

import numpy as np
import torch

from .utils import (
    calculate_new_spacing,
    calculate_target_shape_from_spacing,
    fourier_rescale_dimension,
    make_rfft_hermitian,
    normalize_spacing,
)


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
    # Case 1: Spacing-based rescaling
    if target_spacing is not None:
        if source_spacing is None:
            raise ValueError(
                "source_spacing is required when target_spacing is specified"
            )
        if target_shape is not None:
            raise ValueError("Cannot specify both target_spacing and target_shape")

        # Normalize to tuples. Unpacking to exactly 3 names (rather than casting)
        # gives a real runtime check: this raises if normalize_spacing(ndim=3)
        # ever returns something other than 3 values.
        source_d, source_h, source_w = normalize_spacing(source_spacing, 3)
        source_spacing_3d: tuple[float, float, float] = (source_d, source_h, source_w)
        target_d, target_h, target_w = normalize_spacing(target_spacing, 3)
        target_spacing_3d: tuple[float, float, float] = (target_d, target_h, target_w)

        # Early return if no change needed
        if np.allclose(source_spacing_3d, target_spacing_3d, atol=1e-8):
            return image, source_spacing_3d

        # Calculate target_shape from spacing ratio
        source_d_px, source_h_px, source_w_px = image.shape[-3:]
        new_d, new_h, new_w = calculate_target_shape_from_spacing(
            (source_d_px, source_h_px, source_w_px),
            source_spacing_3d,
            target_spacing_3d,
        )
        target_shape = (new_d, new_h, new_w)

    # Case 2: Shape-based rescaling
    elif target_shape is not None:
        # Set default source_spacing if not provided
        source_d, source_h, source_w = normalize_spacing(
            1.0 if source_spacing is None else source_spacing, 3
        )
        source_spacing_3d = (source_d, source_h, source_w)

    # Neither specified
    else:
        raise ValueError("Either target_spacing or target_shape must be specified")

    # place image center at array indices [0, 0, 0] and compute its rfft3
    # ifftshift moves the centre [n // 2] to [0]; fftshift would move [(n + 1) // 2]
    # there, one sample off along odd dimensions
    image = torch.fft.ifftshift(image, dim=(-3, -2, -1))
    dft = torch.fft.rfftn(image, dim=(-3, -2, -1))

    # Fourier pad/crop
    image_d, image_h, image_w = image.shape[-3:]
    dft = fourier_rescale_rfft_3d(
        dft=dft,
        image_shape=(image_d, image_h, image_w),
        target_shape=target_shape,
        fftshift=False,
    )
    new_shape = target_shape

    # transform back to real space and recenter
    if preserve_mean:
        # we changed the number of elements in the FT so set norm='forward' to
        # deactivate default fft normalization by 1/n and normalize by correct factor
        rescaled_image = torch.fft.irfftn(
            dft, dim=(-3, -2, -1), s=new_shape, norm="forward"
        )
        rescaled_image = rescaled_image * (1 / np.prod(image.shape[-3:]))
    else:
        rescaled_image = torch.fft.irfftn(dft, dim=(-3, -2, -1), s=new_shape)
    # fftshift moves [0] back to the centre [n // 2] for odd and even sizes
    rescaled_image = torch.fft.fftshift(rescaled_image, dim=(-3, -2, -1))

    # Calculate new spacing after rescaling
    new_spacing_d, new_spacing_h, new_spacing_w = calculate_new_spacing(
        source_spacing_3d, (image_d, image_h, image_w), new_shape
    )
    new_spacing: tuple[float, float, float] = (
        new_spacing_d,
        new_spacing_h,
        new_spacing_w,
    )

    return rescaled_image, new_spacing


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
    d, h, w = image_shape
    target_d, target_h, target_w = target_shape
    if (target_d, target_h, target_w) == (d, h, w):
        return dft

    # Handle depth dimension (regular FFT dimension)
    if target_d != d:
        dft = fourier_rescale_dimension(
            dft,
            dim=-3,
            source_dim_length=d,
            target_dim_length=target_d,
            is_rfft=False,
            fftshifted=fftshift,
        )

    # Handle height dimension (regular FFT dimension)
    if target_h != h:
        dft = fourier_rescale_dimension(
            dft,
            dim=-2,
            source_dim_length=h,
            target_dim_length=target_h,
            is_rfft=False,
            fftshifted=fftshift,
        )

    # Handle width dimension (rfft dimension)
    if target_w != w:
        dft = fourier_rescale_dimension(
            dft, dim=-1, source_dim_length=w, target_dim_length=target_w, is_rfft=True
        )

    return make_rfft_hermitian(dft, (target_d, target_h, target_w), fftshifted=fftshift)
