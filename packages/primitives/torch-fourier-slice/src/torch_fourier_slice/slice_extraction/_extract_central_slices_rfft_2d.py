import einops
import torch
from torch_grid_utils import fftfreq_to_dft_coordinates
from torch_image_interpolation import sample_image_2d

from .._dft_utils import _resample_rfft_edge
from .._grids import _central_line_fftfreq_grid


def extract_central_slices_rfft_2d(
    image_rfft: torch.Tensor,
    image_shape: tuple[int, int],
    rotation_matrices: torch.Tensor,  # (..., 2, 2)
    fftfreq_max: float | None = None,
    yx_matrices: bool = False,
) -> torch.Tensor:
    """Extract central slices (lines) from an fftshifted rfft of a 2D image.

    Each rotation matrix rotates the line's frequency coordinates (line frame)
    into the image frame, a passive rotation: the line extracted with `R` is that
    of the image rotated by `R^T`. `project_2d_to_1d` takes the active rotation
    `R`.

    Parameters
    ----------
    image_rfft : torch.Tensor
        `(h, w // 2 + 1)` rfft of a 2D image, fftshifted along the `h` dimension.
    image_shape : tuple[int, int]
        `(h, w)` shape of the real-space image that `image_rfft` was computed from.
    rotation_matrices : torch.Tensor
        `(..., 2, 2)` array of (passive) rotation matrices defining the
        orientation of each central line. Matrices left-multiply xy column
        vectors unless `yx_matrices` is `True`.
    fftfreq_max : float | None, optional
        Maximum frequency (cycles per pixel) to extract. Samples beyond it are
        set to zero. If `None` (default), all frequencies are extracted.
    yx_matrices : bool, optional
        Set to `True` if the provided matrices left-multiply yx column vectors
        instead of xy column vectors. Default is `False`.

    Returns
    -------
    torch.Tensor
        `(..., w // 2 + 1)` array of central lines, one per rotation matrix, as
        rffts of 1D projections. Values are sampled with bilinear interpolation.
    """
    rotation_matrices = rotation_matrices.to(torch.float32)

    # generate grid of DFT sample frequencies for a central slice spanning the x-plane
    freq_grid = _central_line_fftfreq_grid(
        image_shape=image_shape,
        rfft=True,
        fftshift=True,
        device=image_rfft.device,
    )  # (w, 2) yx coords

    # keep track of some shapes
    stack_shape = tuple(rotation_matrices.shape[:-2])
    rfft_shape = (freq_grid.shape[-2],)
    output_shape = (*stack_shape, *rfft_shape)

    # get (b, 2, 1) array of yx coordinates to rotate
    if fftfreq_max is not None:
        freq_grid_mask = torch.linalg.norm(freq_grid, dim=-1) <= fftfreq_max  # (w,)
        valid_coords = freq_grid[freq_grid_mask, ...]
    else:
        freq_grid_mask = torch.ones(
            size=rfft_shape, dtype=torch.bool, device=image_rfft.device
        )
        valid_coords = freq_grid
    valid_coords = einops.rearrange(valid_coords, "b yx -> b yx 1")

    # rotation matrices rotate xyz coordinates, make them rotate zyx coordinates
    # xy:
    # [a b] [x]   [ax + by]   [x']
    # [c d] [y] = [cx + dy] = [y']
    #
    # yx:
    # [d c] [y]   [cx + dy]   [y']
    # [b a] [x] = [ax + by] = [x']
    if not yx_matrices:
        rotation_matrices = torch.flip(rotation_matrices, dims=(-2, -1))

    # add extra dim to rotation matrices for broadcasting
    rotation_matrices = einops.rearrange(rotation_matrices, "... i j -> ... 1 i j")

    # rotate all valid coordinates by each rotation matrix
    rotated_coords = rotation_matrices @ valid_coords  # (..., b, yx, 1)

    # remove last dim of size 1
    rotated_coords = einops.rearrange(rotated_coords, "... b yx 1 -> ... b yx")

    # flip coordinates that ended up in redundant half transform after rotation
    conjugate_mask = rotated_coords[..., 1] < 0
    rotated_coords[conjugate_mask, ...] *= -1

    # convert frequencies to array coordinates in fftshifted DFT
    dft_coords = fftfreq_to_dft_coordinates(
        frequencies=rotated_coords, image_shape=image_shape, rfft=True, fftshift=True
    )  # (...) rfft
    samples = sample_image_2d(
        image=image_rfft, coordinates=dft_coords, interpolation="bilinear"
    )

    # the interpolator zeroes points whose stencil leaves the stored array, read
    # those periodically instead (e.g. next to the Nyquist plane, which an
    # fftshifted DFT stores only at -n/2)
    samples = _resample_rfft_edge(
        samples, image_rfft, rotated_coords, dft_coords, image_shape
    )

    # take complex conjugate of values from redundant half transform
    samples[conjugate_mask] = torch.conj(samples[conjugate_mask])

    # insert samples back into DFTs
    projection_image_dfts = torch.zeros(
        output_shape, device=image_rfft.device, dtype=image_rfft.dtype
    )
    projection_image_dfts[..., freq_grid_mask] = samples

    return projection_image_dfts
