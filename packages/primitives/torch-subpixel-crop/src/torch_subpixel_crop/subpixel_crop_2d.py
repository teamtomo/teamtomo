"""Extract 2D subimages with subpixel precision."""

from typing import Optional

import einops
import torch
from torch_fourier_shift import fourier_shift_dft_2d, fourier_shift_image_2d

from torch_subpixel_crop._integer_crop import crop_integer_patches_2d


def subpixel_crop_2d(
    image: torch.Tensor,
    positions: torch.Tensor,
    sidelength: int,
    mask: Optional[torch.Tensor] = None,
    return_rfft: bool = False,
    decenter: bool = False,
):
    """Extract square patches from 2D images with subpixel precision.

    Parameters
    ----------
    image : torch.Tensor
        `(b, h, w)` or `(h, w)` array of 2D images.
    positions : torch.Tensor
        `(..., b, 2)` or `(..., 2)` array of coordinates for patch centers.
    sidelength : int
        Sidelength of square patches extracted from `images`.
    mask : torch.Tensor
        Optional mask to apply in real space before FFT, shape (size, size)
         or broadcastable to (..., b, size, size)
    return_rfft : bool, default False
        If `True`, return the rft of the patches. It can save an FFT
         operation because the subpixel shift already requires an FFT. The returned
         rffts have their origin at (0, 0)
    decenter : bool, default False
        In case the patches are returned as rft, optionally also apply an
         additional shift of sidelength // 2 so that the real space image has its origin
         at 0. NOTE: this does not change the origin in Fourier space, the rffts
         still have their origin at (0, 0)

    Returns
    -------
    patches : torch.Tensor
        `(..., b, sidelength, sidelength)` or `(..., sidelength, sidelength)`
        array of patches.
    """
    # Handle unbatched input
    if image.ndim == 2:
        input_images_are_batched = False
        image = einops.rearrange(image, "h w -> 1 h w")
        positions = einops.rearrange(positions, "... yx -> ... 1 yx")
    else:
        input_images_are_batched = True

    # Flatten batch dimensions
    positions, ps = einops.pack([positions], pattern="* batch yx")

    # Process ALL images at once (no loop!)
    patches = _extract_patches_batched(
        images=image,  # (batch, h, w)
        positions=positions,  # (..., batch, 2)
        output_image_sidelength=sidelength,
        mask=mask,
        return_rfft=return_rfft,
        decenter=decenter,
    )

    # Restore original shape
    [patches] = einops.unpack(patches, pattern="* batch h w", packed_shapes=ps)

    if not input_images_are_batched:
        patches = einops.rearrange(patches, "... 1 h w -> ... h w")

    return patches


def _extract_patches_batched(
    images: torch.Tensor,  # (batch, h, w)
    positions: torch.Tensor,  # (n, batch, 2)
    output_image_sidelength: int,
    mask: Optional[torch.Tensor] = None,
    return_rfft: bool = False,
    decenter: bool = False,
) -> torch.Tensor:  # (n, batch, ph, pw)
    batch = images.shape[0]
    _, batch_check, _ = positions.shape
    if batch != batch_check:
        raise ValueError("Mismatch in batch size for images and positions.")

    # Find integer positions and shifts
    integer_positions = torch.round(positions)
    shifts = integer_positions - positions  # (n_pos, batch, 2)

    # Extract integer-aligned patches, zero outside the image
    ph = pw = output_image_sidelength
    patches = crop_integer_patches_2d(
        images=images,
        integer_positions=integer_positions,
        sidelength=output_image_sidelength,
    )  # (n_pos, batch, ph, pw)

    if mask is not None:
        patches = patches * mask

    if return_rfft:
        # fft the patches
        patches_dft = torch.fft.rfftn(patches, dim=(-2, -1))

        if decenter:
            # move the patch centre [pw // 2] to [0] (ifftshift for odd and even)
            shifts = shifts - pw // 2

        # apply the subpixel shift
        patches_dft = fourier_shift_dft_2d(
            dft=patches_dft,
            image_shape=(ph, pw),
            shifts=shifts,
            rfft=True,
            fftshifted=False,
        )

        return patches_dft

    else:
        patches = fourier_shift_image_2d(image=patches, shifts=shifts)
        return patches
