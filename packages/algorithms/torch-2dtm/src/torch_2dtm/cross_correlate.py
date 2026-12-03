"""Cross-correlation functions."""

import platform

import einops
import torch
from einops._torch_specific import allow_ops_in_compiled_graph
from torch_fourier_slice import extract_central_slices_rfft_3d
from torch_grid_utils import image_shape_from_dft_shape

from torch_2dtm.utils import normalize_template_projection

# compile normalization utility function
allow_ops_in_compiled_graph()
if platform.system() == "Linux":
    COMPILE_BACKEND = "aot_eager"  # More stable than inductor on Linux
else:
    COMPILE_BACKEND = "inductor"  # inductor for macOS

normalize_template_projection_compiled = torch.compile(
    normalize_template_projection, backend=COMPILE_BACKEND
)


def match_template_dft_2d(
    image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    filters: torch.Tensor,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """Batched projection and cross-correlation with a set of filters.

    Note that this function returns a cross-correlation image which is the
    same size as the input image prior to FFT calculation.

    The template volume should be prepared with its centre (index `d // 2`) moved
    to the array origin before the transform, and the result fftshifted along the
    two non-rfft dimensions::

        template_dft = torch.fft.fftshift(
            torch.fft.rfftn(torch.fft.ifftshift(volume, dim=(-3, -2, -1))),
            dim=(-3, -2),
        )

    With this convention the cross-correlation peak for a template whose
    projection is found at `image[y:y + h, x:x + w]` is at index `(y, x)`.

    Parameters
    ----------
    image_dft : torch.Tensor
        `(h_im, w_im // 2 + 1)` fourier transform (rfft) of the real space image.
        Any filters etc are assumed to have already been applied to this image.
    template_dft : torch.Tensor
        `(d, d, d // 2 + 1)` fftshifted fourier transform (rfft) of the real valued
        cubic template volume to take Fourier slices from. See above for the
        expected preparation.
    rotation_matrices : torch.Tensor
        `(b, 3, 3)` batched rotation matrices to rotate slices sampled from the
        template fourier transform.
    filters : torch.Tensor
        `(..., d, d // 2 + 1)` filters (e.g. a CTF per defocus value)
        multiplied with each Fourier slice. The slices are in standard,
        non-fftshifted rfft layout (DC at index `[0, 0]`) at this point, so
        the filters must be too. Leading dimensions broadcast against the
        orientation batch.
    image_shape : tuple[int, int]
        `(h_im, w_im)` real space shape of the image, needed because the rfft of
        widths `2k` and `2k + 1` have the same number of columns. A `ValueError` is
        raised if it does not match `image_dft`.

    Returns
    -------
    torch.Tensor
        `(..., b, h_im, w_im)` cross-correlation of the image with the
        template projection for each filter (leading dimensions of `filters`,
        e.g. defocus values) and orientation `b`.
    """
    # Grab relevant dimensions. The template volume is cubic, so its real space
    # width equals its height (which can't be recovered from the rfft width alone).
    _, h, w = image_shape_from_dft_shape(
        template_dft.shape, rfft=True, assume_square=True
    )
    h_im, w_im = image_shape_from_dft_shape(
        image_dft.shape, rfft=True, image_shape=image_shape
    )

    # Extract central slice(s) from the template volume
    fourier_slices = extract_central_slices_rfft_3d(
        volume_rfft=template_dft,
        rotation_matrices=rotation_matrices,
    )  # (b, h, w)
    fourier_slices = torch.fft.ifftshift(fourier_slices, dim=(-2,))
    fourier_slices[..., 0, 0] = 0 + 0j  # zero out the DC component (mean zero)
    fourier_slices *= -1  # flip contrast

    # Apply the projective filters with broadcasting
    filters = einops.rearrange(filters, "... h w -> ... 1 h w")
    fourier_slices = fourier_slices * filters  # (..., b, h, w)

    # Inverse Fourier transform into real space and normalize. The irfft output
    # has the projection centre at the array origin; move it to index n // 2.
    projections = torch.fft.irfftn(fourier_slices, dim=(-2, -1), s=(h, w))
    projections = torch.fft.fftshift(projections, dim=(-2, -1))
    projections = normalize_template_projection_compiled(
        projections, (h, w), (h_im, w_im)
    )

    # Padded forward Fourier transform for cross-correlation
    projections_dft = torch.fft.rfftn(projections, dim=(-2, -1), s=(h_im, w_im))

    # Zero the DC component (set mean zero)
    projections_dft[..., 0, 0] = 0 + 0j

    # Cross correlation step by element-wise multiplication
    projections_dft = image_dft * torch.conj(projections_dft)
    cross_correlation = torch.fft.irfftn(projections_dft, dim=(-2, -1), s=(h_im, w_im))

    return cross_correlation  # (..., h_im, w_im)
