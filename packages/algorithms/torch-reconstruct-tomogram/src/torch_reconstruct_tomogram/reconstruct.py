"""(sub-)tomogram reconstruction in pytorch."""

import copy
import functools
from typing import Any

import einops
import numpy as np
import torch
from torch_fourier_rescale import fourier_rescale_rfft_2d
from torch_fourier_slice import gridding_correction as _gridding_correction
from torch_fourier_slice import insert_central_slices_rfft_3d_multichannel
from torch_tilt_series import (
    TiltSeries,
    calculate_ctf_at_points,
    load_tilt_series_images,
    preprocess_tilt_series_images,
)

from torch_reconstruct_tomogram.projection import _extract_particle_tilt_series

_PAD_FACTOR = 2.0
_INTERPOLATION = "linear"


def _writable(data):
    if isinstance(data, np.ndarray) and not data.flags.writeable:
        data = data.copy()
    return data


def _reconstruct_subvolume(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    points_zyx: torch.Tensor,
    sidelength: int,
    output_pixel_spacing: float | None = None,
    gridding_correction: bool = True,
    ctf_weighting: bool = False,
) -> torch.Tensor:
    """Reconstruct subvolume(s), given already-loaded images."""
    device = images.device
    input_pixel_spacing = tilt_series.pixel_spacing  # raises if unset
    if output_pixel_spacing is None:
        output_pixel_spacing = input_pixel_spacing

    points_zyx = torch.as_tensor(_writable(points_zyx), device=device).float()
    points_zyx, ps = einops.pack([points_zyx], "* zyx")

    # insert with the transpose of the tomogram -> detector projection (Fourier
    # slice theorem); it includes the per-tilt scales
    projection = (
        tilt_series.projection_matrices[:, :3, :3] @ tilt_series.tomo2sample[:3, :3]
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

    insert = functools.partial(
        insert_central_slices_rfft_3d_multichannel,
        volume_shape=(sidelength_padded_output,) * 3,
        rotation_matrices=rotation_matrices,
        fftfreq_max=0.5,
        interpolation=_INTERPOLATION,
    )

    if not ctf_weighting:
        patches_rfft, weights = insert(image_rfft=particle_tilt_series_rfft)

        # one weight volume per position, clamped (as torch-fourier-slice's
        # backproject does) so sparsely sampled frequencies, with weights below
        # 1, are not amplified into noise; dividing in place keeps peak memory
        # down
        patches_rfft /= weights.clamp_(min=1.0)
    else:
        # CTF of each patch centre in each tilt, in torch-ctf's sign: multiplying
        # by it inverts the contrast of the images, which marks a CTF-weighted
        # reconstruction
        ctfs = calculate_ctf_at_points(
            tilt_series,
            points_zyx,
            image_shape=(sidelength_padded_output, sidelength_padded_output),
            pixel_spacing=output_pixel_spacing,
        ).to(device)
        ctfs = einops.rearrange(
            ctfs, "n_positions n_tilts h w_rfft -> n_tilts n_positions h w_rfft"
        )

        # as in Warp: insert the CTF-multiplied tilts with |CTF| as weights, so
        # each patch's weights sum |CTF| over the tilts that sample a voxel
        patches_rfft, ctf_weights = insert(
            image_rfft=particle_tilt_series_rfft * ctfs, weights=ctfs.abs()
        )
        # interpolation weights alone, shared by all patches
        _, weights = insert(
            image_rfft=torch.zeros_like(particle_tilt_series_rfft[:, :1])
        )

        # every voxel becomes the |CTF|-weighted average of the phase-flipped
        # tilts; as above, voxels with less than a full sample's interpolation
        # weight are not amplified
        patches_rfft *= weights.clamp_(max=1.0) / ctf_weights.clamp_(min=1e-6)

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


def _resolve_images(
    tilt_series: TiltSeries,
    images: torch.Tensor | None,
    preprocess: bool,
    **preprocessing_kwargs: Any,
) -> torch.Tensor:
    """Load the tilt images for a reconstruction, or accept caller-held ones.

    When `images` is None the images matching `tilt_series`' geometry are read
    from `tilt_series.image_path`. A caller already holding pixel data passes
    it directly instead - e.g. the even/odd halves of a dose-fractionated
    movie, which need never touch disk.

    `preprocess` applies either way: this replaces the loading step only, so
    several image stacks passed through here are preprocessed identically.
    """
    if images is None:
        resolved = load_tilt_series_images(tilt_series)
    else:
        n_tilts = len(tilt_series.tilt_angles)
        if len(images) != n_tilts:
            raise ValueError(
                f"images has {len(images)} tilts but tilt_series geometry "
                f"describes {n_tilts}. Supplied images must already be selected "
                "and ordered to match tilt_series.tilt_angles; "
                "tilt_series.image_indices is not applied to them."
            )
        resolved = torch.as_tensor(_writable(images)).float()
    if preprocess:
        resolved = preprocess_tilt_series_images(resolved, **preprocessing_kwargs)
    return resolved


def _taper_field_of_view(
    images: torch.Tensor,
    edge_taper: float,
    input_pixel_spacing: float,
    output_pixel_spacing: float,
) -> torch.Tensor:
    """Fade each image's outer `edge_taper` output voxels to its mean.

    Each tilt's field-of-view edge is otherwise backprojected along that tilt's
    direction, which draws lines through the tomogram. The width is given in
    output voxels and converted to input pixels, so it covers the same part of
    the tomogram whatever the input pixel spacing.
    """
    width = edge_taper * output_pixel_spacing / input_pixel_spacing
    if width <= 0:
        return images

    def ramp(n: int) -> torch.Tensor:
        # cosine from 0 at the image edge to 1 at `width` pixels inside it
        x = torch.arange(n, device=images.device, dtype=images.dtype) + 0.5
        distance = torch.minimum(x, n - x) / min(width, n / 2)
        return 0.5 - 0.5 * torch.cos(torch.pi * distance.clamp(max=1.0))

    h, w = images.shape[-2:]
    mask = ramp(h)[:, None] * ramp(w)[None, :]
    mean = images.mean(dim=(-2, -1), keepdim=True)
    return mean + (images - mean) * mask


def reconstruct_subvolume(
    tilt_series: TiltSeries,
    points_zyx: torch.Tensor,
    sidelength: int,
    output_pixel_spacing: float | None = None,
    images: torch.Tensor | None = None,
    preprocess: bool = True,
    edge_taper: float = 16,
    *,
    gridding_correction: bool = True,
    ctf_weighting: bool = False,
    **preprocessing_kwargs: Any,
) -> torch.Tensor:
    """Reconstruct 3D patch(es) at location(s) in the sample.

    Rank-polymorphic: points `(..., 3)` give subvolumes `(..., d, h, w)`.

    Parameters
    ----------
    tilt_series : TiltSeries
        Projection geometry, plus `image_path` / `image_indices` to load the
        raw images (unless `images` is given) and `pixel_spacing`.
    points_zyx : torch.Tensor
        `(..., 3)` zyx coordinates of the subvolume centers in Angstroms,
        relative to the tomogram center.
    sidelength : int
        Subvolume sidelength in output voxels.
    output_pixel_spacing : float | None
        Voxel size of the output in Angstroms; defaults to
        `tilt_series.pixel_spacing`. The per-tilt 2D crops are
        Fourier-rescaled to this pixel size before 3D reconstruction.
    images : torch.Tensor | None
        `(n_tilts, h, w)` images to use instead of reading
        `tilt_series.image_path`, already selected and ordered to match
        `tilt_series.tilt_angles` (`tilt_series.image_indices` is not applied
        to them). `preprocess` still applies, so several stacks passed this
        way are preprocessed identically. The computation runs on
        `images.device`.
    preprocess : bool
        Preprocess the images with
        `torch_tilt_series.preprocess_tilt_series_images`: plane subtraction,
        removal of the mean (no high- or low-pass by default) and central-crop
        normalization.
    edge_taper : float
        Width in output voxels over which each image's border is faded to the
        image mean (cosine), applied after preprocessing and also with
        `preprocess=False`. Without it each tilt's field-of-view edge is
        backprojected as a line through the tomogram. 0 turns it off.
    gridding_correction : bool
        Divide the real-space result by sinc^2, which undoes the attenuation
        from linear interpolation in Fourier space. Turn it off for networks
        trained on uncorrected subvolumes, such as MissAlignment's.
    ctf_weighting : bool
        Weight the reconstruction by the CTF of the tilts, as Warp does, using
        the CTF parameters in `tilt_series.ctf`. Each subvolume's crops are
        multiplied by their CTF at the subvolume center
        (`torch_tilt_series.calculate_ctf_at_points`), inserted with `|CTF|`
        as weights and divided by the summed `|CTF|`: every frequency is the
        `|CTF|`-weighted average of the phase-flipped tilts. The contrast is
        inverted relative to the images (dark particles come back bright), which
        marks a CTF-weighted reconstruction, and the CTF amplitude is not
        deconvolved. The CTF
        spreads a point over about `wavelength * defocus / resolution` (~100
        Angstroms at 2 um defocus and 4 Angstroms), and only what falls inside
        the crops (twice `sidelength`) is recovered, so `sidelength` times the
        output pixel spacing should be at least that spread.
    **preprocessing_kwargs : Any
        Forwarded to `preprocess_tilt_series_images`, overriding its defaults
        (`low`, `high`, `falloff`, `bandpass_padding`, `subtract_background`,
        `normalize`); see its docstring. Pass `low=` for a high-pass.

    Returns
    -------
    torch.Tensor
        `(..., sidelength, sidelength, sidelength)` subvolumes.
    """
    images = _resolve_images(tilt_series, images, preprocess, **preprocessing_kwargs)
    pixel_spacing = tilt_series.pixel_spacing  # raises if unset
    images = _taper_field_of_view(
        images,
        edge_taper,
        input_pixel_spacing=pixel_spacing,
        output_pixel_spacing=output_pixel_spacing or pixel_spacing,
    )
    return _reconstruct_subvolume(
        tilt_series,
        images,
        points_zyx,
        sidelength,
        output_pixel_spacing=output_pixel_spacing,
        gridding_correction=gridding_correction,
        ctf_weighting=ctf_weighting,
    )


def _cosine_taper_window(core_length: int, margin: int, device) -> torch.Tensor:
    """1D cosine-taper window, flat in the middle, tapered at the edges.

    1.0 over the central `core_length` samples, cosine-tapered from 0 up to 1
    (and back down to 0) over `margin` samples on each side. Total length is
    core_length + 2 * margin.
    """
    if margin == 0:
        return torch.ones(core_length, device=device)
    ramp = 0.5 * (1 - torch.cos(torch.linspace(0, torch.pi, margin, device=device)))
    core = torch.ones(core_length, device=device)
    return torch.cat([ramp, core, ramp.flip(0)])


def _clipped_placement(
    center: int, half: int, patch_sidelength: int, n: int
) -> tuple[slice, slice]:
    """Source (patch) and destination (volume) slices along one axis.

    The patch spans [center - half, center - half + patch_sidelength) in the
    volume; both slices are clipped to the volume bounds [0, n). The
    slices are empty when the patch lies entirely outside the volume.
    """
    lo = center - half
    hi = lo + patch_sidelength
    clipped_lo = max(lo, 0)
    clipped_hi = max(min(hi, n), clipped_lo)
    return slice(clipped_lo - lo, clipped_hi - lo), slice(clipped_lo, clipped_hi)


def _summed_window_1d(
    window_1d: torch.Tensor, centers: list[int], half: int, n: int
) -> torch.Tensor:
    """Sum of 1D windows placed at each center, clipped to [0, n)."""
    total = torch.zeros(n, dtype=window_1d.dtype, device=window_1d.device)
    for center in centers:
        src, dst = _clipped_placement(center, half, len(window_1d), n)
        total[dst] += window_1d[src]
    return total


def reconstruct_tomogram(
    tilt_series: TiltSeries,
    volume_shape: tuple[int, int, int],
    sidelength: int,
    batch_size: int | None = None,
    output_pixel_spacing: float | None = None,
    blend_margin: int | None = None,
    images: torch.Tensor | None = None,
    preprocess: bool = True,
    edge_taper: float = 16,
    *,
    gridding_correction: bool = True,
    ctf_weighting: bool = False,
    **preprocessing_kwargs: Any,
) -> torch.Tensor:
    """Reconstruct the full tomogram by tiling reconstructed patches in 3D.

    Parameters
    ----------
    tilt_series : TiltSeries
        Projection geometry, plus `image_path` / `image_indices` to load the
        raw images (unless `images` is given) and `pixel_spacing`.
    volume_shape : tuple[int, int, int]
        `(d, h, w)` shape of the output tomogram in voxels.
    sidelength : int
        Spacing between patch centers in voxels; patches are reconstructed on
        a grid tiling `volume_shape`.
    batch_size : int | None
        Reconstruct at most this many patches at a time, to bound memory;
        defaults to all patches at once.
    output_pixel_spacing : float | None
        Voxel size of the output in Angstroms; defaults to
        `tilt_series.pixel_spacing`.
    blend_margin : int | None
        Extra margin in voxels around each patch, which is reconstructed at
        `sidelength + 2 * blend_margin`; overlapping patches are
        cosine-tapered and blended over this margin. Defaults to
        `sidelength // 4`.
    images : torch.Tensor | None
        `(n_tilts, h, w)` images to use instead of reading
        `tilt_series.image_path`, already selected and ordered to match
        `tilt_series.tilt_angles` (`tilt_series.image_indices` is not applied
        to them). `preprocess` still applies, so several stacks passed this
        way are preprocessed identically: pass the same `tilt_series` with
        each half's images to get even/odd half-tomograms sharing one
        alignment. The computation runs on `images.device`.
    preprocess : bool
        Preprocess the images with
        `torch_tilt_series.preprocess_tilt_series_images`: plane subtraction,
        removal of the mean (no high- or low-pass by default) and central-crop
        normalization.
    edge_taper : float
        Width in output voxels over which each image's border is faded to the
        image mean (cosine), applied after preprocessing and also with
        `preprocess=False`. Without it each tilt's field-of-view edge is
        backprojected as a line through the tomogram. 0 turns it off.
    gridding_correction : bool
        Divide the real-space result by sinc^2, which undoes the attenuation
        from linear interpolation in Fourier space. Turn it off for networks
        trained on uncorrected subvolumes, such as MissAlignment's.
    ctf_weighting : bool
        Weight every patch by the CTF of the tilts, as Warp does; see
        `reconstruct_subvolume`. The contrast is inverted relative to a
        reconstruction without it (dark particles come back bright). Each
        patch is corrected with the defocus at its center, so smaller patches
        follow the defocus gradient across the tilted sample more closely, but
        each patch (`sidelength + 2 * blend_margin` voxels) should be at least
        as large as the CTF's spread of a point; a larger `blend_margin` grows
        the patches without changing their spacing.
    **preprocessing_kwargs : Any
        Forwarded to `preprocess_tilt_series_images`, overriding its defaults
        (`low`, `high`, `falloff`, `bandpass_padding`, `subtract_background`,
        `normalize`); see its docstring. Pass `low=` for a high-pass.

    Returns
    -------
    torch.Tensor
        `(d, h, w)` tomogram on the compute device.
    """
    images = _resolve_images(tilt_series, images, preprocess, **preprocessing_kwargs)

    pixel_spacing = tilt_series.pixel_spacing  # raises if unset
    if output_pixel_spacing is None:
        output_pixel_spacing = pixel_spacing
    images = _taper_field_of_view(
        images,
        edge_taper,
        input_pixel_spacing=pixel_spacing,
        output_pixel_spacing=output_pixel_spacing,
    )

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

    if ctf_weighting:
        # a CTF built from the exposures is rebuilt on every read: build it once
        # for all patches, on a shallow copy so the caller's series is untouched
        ctf = tilt_series.ctf
        tilt_series = copy.copy(tilt_series)
        tilt_series.ctf = ctf

    chunk_size = batch_size or len(centers_flat)

    for start in range(0, len(centers_flat), chunk_size):
        chunk_centers = centers_flat[start : start + chunk_size]
        chunk_centers_ang = centers_ang_flat[start : start + chunk_size]

        patches_batch = _reconstruct_subvolume(
            tilt_series,
            images,
            chunk_centers_ang,
            patch_sidelength,
            output_pixel_spacing=output_pixel_spacing,
            gridding_correction=gridding_correction,
            ctf_weighting=ctf_weighting,
        )
        patches_batch = patches_batch * window_3d

        for patch, (cz, cy, cx) in zip(patches_batch, chunk_centers, strict=True):
            (src_z, dst_z), (src_y, dst_y), (src_x, dst_x) = (
                _clipped_placement(c, half, patch_sidelength, n)
                for c, n in ((cz, d), (cy, h), (cx, w))
            )
            tomogram[dst_z, dst_y, dst_x].add_(patch[src_z, src_y, src_x])

        del patches_batch

    # every voxel lies in the flat (weight 1) core of at least one patch, so
    # each 1D weight sum is >= 1; the clamp only guards degenerate input
    tomogram /= weight_z.clamp_min(1e-6)[:, None, None]
    tomogram /= weight_y.clamp_min(1e-6)[:, None]
    tomogram /= weight_x.clamp_min(1e-6)

    return tomogram
