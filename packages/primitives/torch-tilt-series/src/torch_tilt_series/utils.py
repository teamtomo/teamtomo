"""Normalization and background-subtraction helpers for tilt-series images."""

import torch


def normalize_on_central_crop(images: torch.Tensor) -> torch.Tensor:
    """Normalize each image to zero mean / unit variance on its central 25% crop.

    Mean and (population) standard deviation are computed over the central
    crop spanning 37.5%-62.5% of each spatial axis, then applied to the whole
    image.

    Parameters
    ----------
    images : torch.Tensor
        `(..., h, w)` images. Normalized independently per image.

    Returns
    -------
    images : torch.Tensor
        `(..., h, w)` normalized images.
    """
    h, w = images.shape[-2:]
    h_crop = slice(int(0.375 * h), int(0.625 * h))
    w_crop = slice(int(0.375 * w), int(0.625 * w))
    crop = images[..., h_crop, w_crop]
    mean = crop.mean(dim=(-2, -1), keepdim=True)
    std = crop.std(dim=(-2, -1), keepdim=True, correction=0)
    return (images - mean) / std


def subtract_plane(images: torch.Tensor) -> torch.Tensor:
    """Fit and subtract a linear background plane `z = a*y + b*x + c` per image.

    Removes low-order illumination/background gradients by least-squares
    fitting a plane to each `(h, w)` image and subtracting it. Batched over
    any leading dimensions; the plane is fit independently per image.

    The fit uses coordinates centered on the image: on the full pixel grid
    the centered y, centered x and constant terms are orthogonal, so each
    coefficient is a sum over the image and no matrix is inverted.

    Parameters
    ----------
    images : torch.Tensor
        `(..., h, w)` images.

    Returns
    -------
    images : torch.Tensor
        `(..., h, w)` images with the fitted plane subtracted.
    """
    h, w = images.shape[-2:]
    device, dtype = images.device, images.dtype
    y = torch.arange(h, device=device, dtype=dtype) - (h - 1) / 2  # sums to 0
    x = torch.arange(w, device=device, dtype=dtype) - (w - 1) / 2  # sums to 0

    mean = images.mean(dim=(-2, -1), keepdim=True)
    a = (images.sum(dim=-1) * y).sum(dim=-1) / (w * (y**2).sum())
    b = (images.sum(dim=-2) * x).sum(dim=-1) / (h * (x**2).sum())
    plane_y = a[..., None, None] * y[:, None]
    plane_x = b[..., None, None] * x[None, :]
    return images - mean - plane_y - plane_x
