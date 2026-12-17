"""Integer-aligned patch extraction by advanced indexing.

Patches are gathered with broadcast per-axis index tensors, so nothing larger
than the output is materialised. Samples that fall outside the image are zero,
matching `grid_sample(mode="nearest", padding_mode="zeros")`, which this
replaces (`grid_sampler_3d` with nearest interpolation is unsupported on MPS).
"""

import torch


def _axis_indices(
    centers: torch.Tensor, sidelength: int, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices along one axis for patches centered at integer `centers`.

    The patch center is at `sidelength // 2`, the DC position of an fftshifted
    DFT, for both odd and even sidelengths.

    Parameters
    ----------
    centers : torch.Tensor
        `(...)` integer patch centers along this axis.
    sidelength : int
        Patch sidelength.
    size : int
        Image size along this axis.

    Returns
    -------
    indices, valid : tuple[torch.Tensor, torch.Tensor]
        `(..., sidelength)` indices clamped into `[0, size - 1]`, and a mask that
        is False where the unclamped index lies outside the image.
    """
    offsets = torch.arange(sidelength, device=centers.device) - sidelength // 2
    indices = centers[..., None] + offsets
    valid = (indices >= 0) & (indices < size)
    return indices.clamp(0, size - 1), valid


def crop_integer_patches_2d(
    images: torch.Tensor, integer_positions: torch.Tensor, sidelength: int
) -> torch.Tensor:
    """Gather `(n, b, p, p)` patches from `(b, h, w)` images.

    `integer_positions` is `(n, b, 2)` and holds integral values (any dtype).
    """
    b, h, w = images.shape
    centers = integer_positions.long()
    rows, rows_valid = _axis_indices(centers[..., 0], sidelength, h)  # (n, b, p)
    cols, cols_valid = _axis_indices(centers[..., 1], sidelength, w)  # (n, b, p)
    batch_idx = torch.arange(b, device=images.device).view(1, b, 1, 1)
    patches = images[batch_idx, rows[..., :, None], cols[..., None, :]]
    patches.masked_fill_(~rows_valid[..., :, None], 0)
    patches.masked_fill_(~cols_valid[..., None, :], 0)
    return patches


def crop_integer_patches_3d(
    image: torch.Tensor, integer_positions: torch.Tensor, sidelength: int
) -> torch.Tensor:
    """Gather `(b, p, p, p)` patches from a `(d, h, w)` volume.

    `integer_positions` is `(b, 3)` and holds integral values (any dtype).
    """
    d, h, w = image.shape
    centers = integer_positions.long()
    z, z_valid = _axis_indices(centers[..., 0], sidelength, d)  # (b, p)
    y, y_valid = _axis_indices(centers[..., 1], sidelength, h)
    x, x_valid = _axis_indices(centers[..., 2], sidelength, w)
    patches = image[z[:, :, None, None], y[:, None, :, None], x[:, None, None, :]]
    patches.masked_fill_(~z_valid[:, :, None, None], 0)
    patches.masked_fill_(~y_valid[:, None, :, None], 0)
    patches.masked_fill_(~x_valid[:, None, None, :], 0)
    return patches
