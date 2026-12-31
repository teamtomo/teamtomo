"""The straightforward reconstruction pipeline, as a slow, readable spec.

This is the pipeline ``torch_reconstruct_tomogram.reconstruct`` computes, one
step per pass with nothing pruned, fused or chunked (it is the package's
implementation before it was restructured for speed). The parity tests hold
the package to it. Keep it simple: a change of behaviour in the package goes
here first, as the plainest code that defines it.

Takes already-loaded, already-preprocessed images.
"""

import einops
import torch
from torch_cryo_image_models import TiltSeries, calculate_ctf_at_points
from torch_fourier_rescale import fourier_rescale_rfft_2d
from torch_fourier_slice import gridding_correction as _gridding_correction
from torch_fourier_slice import insert_central_slices_rfft_3d_multichannel

from torch_reconstruct_tomogram.projection import _extract_particle_tilt_series
from torch_reconstruct_tomogram.reconstruct import (
    _clipped_placement,
    _cosine_taper_window,
    _summed_window_1d,
)

_PAD_FACTOR = 2.0
_INTERPOLATION = "linear"


def _taper_border(images: torch.Tensor, width: float) -> torch.Tensor:
    """Fade the outer `width` pixels of each `(t, h, w)` image to its mean."""
    if width <= 0:
        return images
    mask = torch.ones_like(images[0])
    for dim, n in enumerate(mask.shape):
        # pixel centers' distance to the nearest image edge, 1 at `width` inside
        centers = torch.arange(n, device=images.device) + 0.5
        distance = torch.minimum(centers, n - centers) / min(width, n / 2)
        ramp = (1 - torch.cos(torch.pi * distance.clamp(max=1))) / 2
        mask = mask * (ramp[:, None] if dim == 0 else ramp[None, :])
    mean = images.mean(dim=(-2, -1), keepdim=True)
    return images * mask + mean * (1 - mask)


def reconstruct_subvolume(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    points_zyx: torch.Tensor,
    sidelength: int,
    output_pixel_spacing: float | None = None,
    edge_taper: float = 16,
    gridding_correction: bool = True,
    cos_tilt_weighting: bool = True,
    weight_floor: float = 2.0,
    ctf_weighting: bool = False,
) -> torch.Tensor:
    """Subvolume(s) from already-loaded (and preprocessed) images."""
    spacing = tilt_series.pixel_spacing
    width = edge_taper * (output_pixel_spacing or spacing) / spacing
    return _reconstruct_subvolume(
        tilt_series,
        _taper_border(images, width),
        points_zyx,
        sidelength,
        output_pixel_spacing,
        gridding_correction,
        cos_tilt_weighting,
        weight_floor,
        ctf_weighting,
    )


def _reconstruct_subvolume(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    points_zyx: torch.Tensor,
    sidelength: int,
    output_pixel_spacing: float | None = None,
    gridding_correction: bool = True,
    cos_tilt_weighting: bool = True,
    weight_floor: float = 2.0,
    ctf_weighting: bool = False,
) -> torch.Tensor:
    """Subvolume(s) from images whose borders are already tapered."""
    device = images.device
    input_pixel_spacing = tilt_series.pixel_spacing  # raises if unset
    if output_pixel_spacing is None:
        output_pixel_spacing = input_pixel_spacing

    points_zyx = torch.as_tensor(points_zyx, device=device).float()
    points_zyx, ps = einops.pack([points_zyx], "* zyx")

    # insert with the transpose of the tomogram -> detector projection (Fourier
    # slice theorem); it includes the per-tilt scales
    projection = (
        tilt_series.projection_matrices[:, :3, :3] @ tilt_series.tomo2stage[:3, :3]
    )
    rotation_matrices = projection.mT

    sidelength_padded_output = int(_PAD_FACTOR * sidelength)
    sidelength_padded_native = max(
        1,
        round(sidelength_padded_output * output_pixel_spacing / input_pixel_spacing),
    )

    particle_tilt_series_rfft = _extract_particle_tilt_series(
        tilt_series,
        images,
        points_zyx,
        sidelength=sidelength_padded_native,
        return_rfft=True,
    )

    # the insertion takes the rfft with DC at the origin, as rfftn returns it
    particle_tilt_series_rfft = fourier_rescale_rfft_2d(
        dft=particle_tilt_series_rfft,
        image_shape=(sidelength_padded_native, sidelength_padded_native),
        target_shape=(sidelength_padded_output, sidelength_padded_output),
        fftshift=False,
    )

    particle_tilt_series_rfft = einops.rearrange(
        particle_tilt_series_rfft,
        "n_positions n_tilts h w_rfft -> n_tilts n_positions h w_rfft",
    )

    if cos_tilt_weighting:
        cos_tilt = torch.cos(torch.deg2rad(tilt_series.tilt_angles))
        particle_tilt_series_rfft = (
            particle_tilt_series_rfft * cos_tilt[:, None, None, None]
        )

    patches_rfft, weights = insert_central_slices_rfft_3d_multichannel(
        image_rfft=particle_tilt_series_rfft,
        volume_shape=(sidelength_padded_output,) * 3,
        rotation_matrices=rotation_matrices,
        fftfreq_max=0.5,
        interpolation=_INTERPOLATION,
    )

    # one weight volume per position, clamped so that frequencies sampled by
    # fewer than `weight_floor` tilts are not amplified into noise. Out of
    # place: the Mojo insertion's outputs may not be modified in place
    if not ctf_weighting:
        patches_rfft = patches_rfft / weights.clamp(min=weight_floor)
    else:
        # the |CTF|-weighted average of the phase-flipped tilts, with the same
        # damping of the frequencies sampled by fewer than `weight_floor` tilts
        ctfs = calculate_ctf_at_points(
            tilt_series,
            points_zyx,
            image_shape=(sidelength_padded_output, sidelength_padded_output),
            pixel_spacing=output_pixel_spacing,
        ).transpose(0, 1)
        patches_rfft, ctf_weights = insert_central_slices_rfft_3d_multichannel(
            image_rfft=particle_tilt_series_rfft * ctfs,
            weights=ctfs.abs(),
            volume_shape=(sidelength_padded_output,) * 3,
            rotation_matrices=rotation_matrices,
            fftfreq_max=0.5,
            interpolation=_INTERPOLATION,
        )
        average = patches_rfft / ctf_weights.clamp(min=1e-6)
        patches_rfft = average * weights.clamp(max=weight_floor) / weight_floor

    patches = torch.fft.irfftn(
        patches_rfft,
        s=(sidelength_padded_output,) * 3,
        dim=(-3, -2, -1),
    )

    # central crop keeping the centre [n // 2] at [sidelength // 2]; a symmetric
    # crop of the (always even) padded box would leave sidelength + 1 when odd.
    # The crop is taken straight from the un-fftshifted irfftn output: centred
    # index lo + i of fftshift(patches) is index (i - sidelength // 2) mod n of
    # patches, so only the kept voxels are gathered (no full-volume fftshift)
    n = sidelength_padded_output
    idx = (torch.arange(sidelength, device=device) - sidelength // 2) % n
    patches = patches[..., idx[:, None, None], idx[None, :, None], idx[None, None, :]]

    if gridding_correction:
        patches = patches / _gridding_correction(
            n, _INTERPOLATION, device=device, crop=sidelength
        )
    [patches] = einops.unpack(patches, ps, "* d h w")

    return patches


def reconstruct_tomogram(
    tilt_series,
    images: torch.Tensor,
    volume_shape: tuple[int, int, int],
    sidelength: int,
    output_pixel_spacing: float | None = None,
    blend_margin: int | None = None,
    batch_size: int | None = None,
    edge_taper: float = 16,
    gridding_correction: bool = True,
    cos_tilt_weighting: bool = True,
    weight_floor: float = 2.0,
    ctf_weighting: bool = False,
) -> torch.Tensor:
    """Tomogram from already-loaded (and preprocessed) images.

    ``batch_size`` patches at a time (all at once by default); only the
    benchmarks set it, to fit the spec in memory at realistic sizes.
    """
    pixel_spacing = tilt_series.pixel_spacing
    if output_pixel_spacing is None:
        output_pixel_spacing = pixel_spacing
    images = _taper_border(images, edge_taper * output_pixel_spacing / pixel_spacing)
    if blend_margin is None:
        blend_margin = sidelength // 4
    patch_sidelength = sidelength + 2 * blend_margin
    half = patch_sidelength // 2

    d, h, w = volume_shape
    r = sidelength // 2
    device = images.device

    # patch centers are kept on the host as python ints: they only drive
    # slicing, and reading them back from the device would sync every patch
    z_centers = list(range(r, d + r, sidelength))
    y_centers = list(range(r, h + r, sidelength))
    x_centers = list(range(r, w + r, sidelength))
    # absolute 0-indexed voxel coordinates of each patch center
    centers_flat = [
        (cz, cy, cx) for cz in z_centers for cy in y_centers for cx in x_centers
    ]

    volume_center = torch.tensor([d, h, w], device=device) // 2
    centers_ang_flat = (
        torch.tensor(centers_flat, device=device) - volume_center
    ) * output_pixel_spacing

    window_1d = _cosine_taper_window(sidelength, blend_margin, device=device)
    window_3d = (
        window_1d[:, None, None] * window_1d[None, :, None] * window_1d[None, None, :]
    )

    # accumulate on the compute device. The patch windows are separable and
    # the patch centers lie on a regular grid, so the summed blending weight
    # is an outer product of three 1D sums and never needs a volume of its own
    tomogram = torch.zeros(volume_shape, dtype=torch.float32, device=device)
    weight_z, weight_y, weight_x = (
        _summed_window_1d(window_1d, centers, half, n)
        for centers, n in ((z_centers, d), (y_centers, h), (x_centers, w))
    )

    chunk = batch_size or len(centers_flat)
    for start in range(0, len(centers_flat), chunk):
        patches = _reconstruct_subvolume(
            tilt_series,
            images,
            centers_ang_flat[start : start + chunk],
            patch_sidelength,
            output_pixel_spacing=output_pixel_spacing,
            gridding_correction=gridding_correction,
            cos_tilt_weighting=cos_tilt_weighting,
            weight_floor=weight_floor,
            ctf_weighting=ctf_weighting,
        )
        patches = patches * window_3d
        for patch, (cz, cy, cx) in zip(
            patches, centers_flat[start : start + chunk], strict=True
        ):
            (src_z, dst_z), (src_y, dst_y), (src_x, dst_x) = (
                _clipped_placement(c, half, patch_sidelength, n)
                for c, n in ((cz, d), (cy, h), (cx, w))
            )
            tomogram[dst_z, dst_y, dst_x].add_(patch[src_z, src_y, src_x])
        del patches

    # every voxel lies in the flat (weight 1) core of at least one patch, so
    # each 1D weight sum is >= 1; the clamp only guards degenerate input
    tomogram /= weight_z.clamp_min(1e-6)[:, None, None]
    tomogram /= weight_y.clamp_min(1e-6)[:, None]
    tomogram /= weight_x.clamp_min(1e-6)

    return tomogram
