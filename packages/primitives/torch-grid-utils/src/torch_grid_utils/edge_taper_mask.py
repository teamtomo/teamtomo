"""Mask that fades the edges of an image or volume."""

import torch


def edge_taper_mask(
    image_shape: tuple[int, ...],
    width: float | tuple[float, ...],
    device: torch.device | None = None,
) -> torch.Tensor:
    """Construct a mask that rises from 0 at the edges of an array to 1 inside it.

    Along each axis the mask is a raised cosine of the distance from the nearer edge,
    `0.5 - 0.5 * cos(pi * distance / width)`, and 1 from `width` pixels inwards.
    Distances are measured from the outer border of the array to pixel centers, so the
    outermost pixels are close to 0 but not exactly 0. The axes are multiplied.

    Parameters
    ----------
    image_shape: tuple[int, ...]
        Shape of the array, `(h, w)` for images or `(d, h, w)` for volumes.
    width: float | tuple[float, ...]
        Width of the taper in pixels, for all axes or for each. At most half of the
        axis is used. An axis with a width of 0 is not tapered.
    device: torch.device | None
        Device on which to create the mask. If `None`, the default torch device.

    Returns
    -------
    mask: torch.Tensor
        `image_shape` array with values in [0, 1].
    """
    widths = width if isinstance(width, tuple) else (width,) * len(image_shape)
    mask = torch.ones((), device=device)
    for n, axis_width in zip(image_shape, widths, strict=True):
        profile = torch.ones(n, device=device)
        if axis_width > 0:
            x = torch.arange(n, device=device, dtype=torch.float32) + 0.5
            distance = torch.minimum(x, n - x) / min(axis_width, n / 2)
            profile = 0.5 - 0.5 * torch.cos(torch.pi * distance.clamp(max=1))
        mask = mask[..., None] * profile
    return mask
