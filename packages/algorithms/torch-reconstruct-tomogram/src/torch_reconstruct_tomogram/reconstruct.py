"""(sub-)tomogram reconstruction in pytorch.

Each patch is reconstructed in a box padded to twice its size: its tilt-image
crops are Fourier-transformed, inserted as central slices, divided by the
insertion weights and inverse-transformed, then the central box is kept and
gridding-corrected. The steps are arranged for speed and peak memory (the
same pipeline written plainly, one step per pass, is the spec
``tests/_spec.py``):

* the images are zero-padded once and each crop is a block copy out of an
  ``unfold`` view; the zero padding stands in for out-of-image masks.
* the sub-pixel shift is not a separate phase-ramp pass: the insertion
  already evaluates a per-pixel phase for ``shifts_2d``. A Fourier rescale,
  only needed when the crop is not already at the output pixel spacing,
  treats the Nyquist frequency in a way that does not commute with the
  shift, so then the shift comes first, as in the spec.
* one weight volume: every patch shares the tilt rotations, so every weight
  volume is the same; it is clamped and inverted once. Only the ``|CTF|``
  weights of ``ctf_weighting`` differ between patches.
* a pruned inverse FFT: each 1D inverse transform is followed by the crop
  along its axis, so later axes transform fewer lines.
* one real multiplier holds the gridding correction and, for a tomogram, the
  blending window.
* patches are processed in chunks that fit ``max_memory_gb``; the result does
  not depend on the chunking.
"""

import copy
import functools
from typing import Any

import einops
import numpy as np
import torch
import torch.nn.functional as F
from torch_cryo_image_models import (
    TiltSeries,
    calculate_ctf_at_points,
    load_tilt_series_images,
    preprocess_tilt_series_images,
)
from torch_fourier_rescale import fourier_rescale_rfft_2d
from torch_fourier_shift import fourier_shift_dft_2d
from torch_fourier_slice import gridding_correction as _gridding_correction
from torch_fourier_slice import insert_central_slices_rfft_3d_multichannel
from torch_grid_utils import dft_center, edge_taper_mask

from torch_reconstruct_tomogram.projection import project_points

_PAD_FACTOR = 2.0
_INTERPOLATION = "linear"

# Bytes of working memory per patch, per voxel of the padded box's rfft, at the
# peak of a chunk: the inserted complex data (8) plus either the per-patch
# weights the insertion returns (4) or the first inverse-FFT stage's output (8).
_BYTES_PER_BOX_VOXEL = 8 + 8
_DEFAULT_MAX_MEMORY_GB = 2.0


def _writable(data):
    if isinstance(data, np.ndarray) and not data.flags.writeable:
        data = data.copy()
    return data


def _padded_sizes(
    sidelength: int, input_pixel_spacing: float, output_pixel_spacing: float
) -> tuple[int, int]:
    """Sidelength of a patch's padded box in output voxels and in input pixels.

    A patch is cropped from the tilt images as a ``box_input``-pixel square and,
    when the pixel spacings differ, Fourier-rescaled to ``box_output`` before
    insertion into a ``box_output**3`` volume.
    """
    box_output = int(_PAD_FACTOR * sidelength)
    box_input = max(1, round(box_output * output_pixel_spacing / input_pixel_spacing))
    return box_output, box_input


def _chunk_size(sidelength: int, max_memory_gb: float) -> int:
    """Patches per chunk keeping a chunk's working memory within ``max_memory_gb``.

    Counts the per-patch working set only; the images, the output and (for a
    tomogram) the volume being accumulated come on top.
    """
    if not max_memory_gb > 0:
        raise ValueError(f"max_memory_gb must be positive, got {max_memory_gb}")
    n = int(_PAD_FACTOR * sidelength)
    per_patch = _BYTES_PER_BOX_VOXEL * n * n * (n // 2 + 1)
    return max(1, int(max_memory_gb * 1024**3) // per_patch)


class _PaddedImages:
    """Images zero-padded once, so every patch crop is an in-bounds block copy.

    Patches of ``n`` pixels centred anywhere (inside or outside the image)
    are windows of the padded stack: a window whose centre lies more than
    ``n`` pixels outside the image is clamped into the padding, which is all
    zeros there, so it reads an all-zero patch.
    """

    def __init__(self, images: torch.Tensor, n: int):
        self.crop_size = n
        self.shape = images.shape[-2:]
        self.padded = F.pad(images, (n, n, n, n))
        # (t, H - n + 1, W - n + 1, n, n) view, nothing copied
        self.windows = self.padded.unfold(1, n, 1).unfold(2, n, 1)

    def crop(self, integer_yx: torch.Tensor) -> torch.Tensor:
        """``(p, t, n, n)`` patches centred (at ``n // 2``) on ``integer_yx``.

        ``integer_yx`` is ``(p, t, 2)``.
        """
        n = self.crop_size
        start = integer_yx.long() - n // 2 + n
        r0 = start[..., 0].clamp(0, self.windows.shape[1] - 1)
        c0 = start[..., 1].clamp(0, self.windows.shape[2] - 1)
        tilt = torch.arange(self.windows.shape[0], device=integer_yx.device)
        return self.windows[tilt[None, :], r0, c0]


class _WrapCrop(torch.autograd.Function):
    """`_wrap_crop`, with a backward that writes the padded gradient once.

    Autograd's own backward pads each of the two pieces to the full size and adds
    them, which costs more than the lines the pruned inverse FFT saves.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, n: int, s: int) -> torch.Tensor:
        ctx.dim, ctx.n = dim, n
        h = s // 2
        return torch.cat([x.narrow(dim, n - h, h), x.narrow(dim, 0, s - h)], dim=dim)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        dim, s = ctx.dim, grad.shape[ctx.dim]
        h = s // 2
        dropped = list(grad.shape)
        dropped[dim] = ctx.n - s
        pieces = [grad.narrow(dim, h, s - h), grad.new_zeros(dropped)]
        return torch.cat([*pieces, grad.narrow(dim, 0, h)], dim=dim), None, None, None


def _wrap_crop(x: torch.Tensor, dim: int, n: int, s: int) -> torch.Tensor:
    """Indices ``(i - s // 2) mod n`` for ``i in range(s)`` along ``dim``.

    The centred crop of the un-fftshifted array: centred index ``n // 2 - s // 2
    + i`` of ``fftshift(x)`` is index ``(i - s // 2) mod n`` of ``x``.
    """
    return _WrapCrop.apply(x, dim, n, s)


def _pruned_irfftn_crop(volume_rfft: torch.Tensor, n: int, s: int) -> torch.Tensor:
    """Centred ``s**3`` crop of ``irfftn(volume_rfft, s=(n, n, n))``, computed pruned.

    Equals ``fftshift(irfftn(x))[lo:lo + s] ** 3`` with ``lo = n // 2 - s // 2``.
    The inverse 3D DFT is separable: run it one axis at a time and drop the
    voxels outside the crop right after each axis, so later axes transform
    fewer lines. The Hermitian (last) axis goes last, as ``irfft`` needs.
    """
    x = torch.fft.ifft(volume_rfft, dim=-2)
    x = _wrap_crop(x, -2, n, s)
    x = torch.fft.ifft(x, dim=-3)
    x = _wrap_crop(x, -3, n, s)
    x = torch.fft.irfft(x, n=n, dim=-1)
    return _wrap_crop(x, -1, n, s)


@functools.lru_cache(maxsize=8)
def _inverse_gridding_correction(n: int, s: int, device: torch.device) -> torch.Tensor:
    """``1 / gridding_correction`` over the central ``s**3`` crop of an ``n**3`` box."""
    return _gridding_correction(n, _INTERPOLATION, device=device, crop=s).reciprocal_()


def _insertion_rotations(tilt_series: TiltSeries) -> torch.Tensor:
    """Rotations for the Fourier insertion.

    The transpose of the tomogram -> detector projection (Fourier slice
    theorem), per-tilt scales included. It does not depend on the translations,
    but through the 4x4 matrices autograd would track them and compute a rotation
    gradient that is always zero, so they are detached here.
    """
    # a shallow copy: `TiltSeries.copy` would detach the angles and scales too
    geometry = copy.copy(tilt_series)
    geometry.sample_translations = geometry.sample_translations.detach()
    projection = geometry.projection_matrices[:, :3, :3] @ geometry.tomo2stage[:3, :3]
    return projection.mT


def _reconstruct_patches(
    tilt_series: TiltSeries,
    prepared: _PaddedImages,
    points_zyx: torch.Tensor,
    sidelength: int,
    box_output: int,
    rotation_matrices: torch.Tensor,
    multiplier: torch.Tensor | None,
    cos_tilt_weighting: bool,
    weight_floor: float,
    output_pixel_spacing: float,
    ctf_weighting: bool,
) -> torch.Tensor:
    """``(p, s, s, s)`` patches at ``points_zyx (p, 3)``, times ``multiplier``."""
    if weight_floor <= 0:
        raise ValueError(f"weight_floor must be positive, got {weight_floor}")
    box_input = prepared.crop_size
    device = points_zyx.device

    # projected patch centres, in pixels from the image's array origin
    yx = project_points(tilt_series, points_zyx)
    yx = yx + dft_center(prepared.shape, rfft=False, fftshift=True, device=device)
    integer_yx = torch.round(yx)
    # crop at the rounded position, then shift by (rounded - exact) and by
    # -n // 2 (moving the box centre to the origin, as the insertion expects).
    # The insertion applies the conjugate ramp of its shifts_2d, so it is
    # given the negated total shift
    shift = integer_yx - yx - box_input // 2  # (p, t, 2), input pixels

    patches = prepared.crop(integer_yx)  # (p, t, box_input, box_input)
    if cos_tilt_weighting:
        # a noise weight, not geometry: no gradient to the tilt angles
        cos_tilt = torch.cos(torch.deg2rad(tilt_series.tilt_angles.detach()))
        patches *= cos_tilt[:, None, None]
    patches_rfft = torch.fft.rfftn(patches, dim=(-2, -1))
    del patches

    if box_input != box_output:
        # the rescale halves (padding) or symmetrises (cropping) the Nyquist
        # frequencies, which does not commute with a sub-pixel shift: shift
        # first, at the input sampling, as the spec does
        patches_rfft = fourier_shift_dft_2d(
            patches_rfft,
            image_shape=(box_input, box_input),
            shifts=shift,
            rfft=True,
            fftshifted=False,
        )
        shift = None
        # cropped or padded with DC at index 0, as rfftn returns it and the
        # insertion takes it
        patches_rfft = fourier_rescale_rfft_2d(
            dft=patches_rfft,
            image_shape=(box_input, box_input),
            target_shape=(box_output, box_output),
            fftshift=False,
        )

    ctf_magnitudes = None
    if ctf_weighting:
        # CTF of each patch centre in each tilt, in torch-ctf's sign: multiplying
        # by it inverts the contrast of the images, which marks a CTF-weighted
        # reconstruction. It is real, so it commutes with the insertion's shift
        ctfs = calculate_ctf_at_points(
            tilt_series,
            points_zyx,
            image_shape=(box_output, box_output),
            pixel_spacing=output_pixel_spacing,
        ).to(device)  # (p, t, h, w)
        patches_rfft = patches_rfft * ctfs
        ctf_magnitudes = ctfs.abs().transpose(0, 1)
        del ctfs

    insert = functools.partial(
        insert_central_slices_rfft_3d_multichannel,
        volume_shape=(box_output,) * 3,
        rotation_matrices=rotation_matrices,
        fftfreq_max=0.5,
        interpolation=_INTERPOLATION,
    )
    data, weights = insert(
        image_rfft=patches_rfft.transpose(0, 1),  # (t, p, h, w) view
        shifts_2d=None if shift is None else -shift,
        weights=ctf_magnitudes,
    )
    del ctf_magnitudes

    # the Mojo insertion's outputs are views of one autograd Function, which
    # autograd won't let be modified in place
    in_place = not (torch.is_grad_enabled() and data.requires_grad)
    if ctf_weighting:
        # interpolation weights alone, shared by all patches
        no_data = torch.zeros_like(patches_rfft[:1]).transpose(0, 1)
        _, sampling = insert(image_rfft=no_data)
        # every voxel becomes the |CTF|-weighted average of the phase-flipped
        # tilts, scaled down as below where fewer than `weight_floor` tilts
        # sample it: a constant CTF gives the result without CTF weighting, up
        # to its sign
        sampled = sampling[0].clamp(max=weight_floor) / weight_floor
        del sampling
        if in_place:
            inverse_weight = weights.clamp_(min=1e-6).reciprocal_().mul_(sampled)
        else:
            inverse_weight = sampled / weights.clamp(min=1e-6)
        del sampled
    else:
        # every patch shares the rotations, so every weight volume is the same.
        # It is clamped so that frequencies sampled by fewer than `weight_floor`
        # tilts are not amplified into noise.
        # `clamp` makes a new tensor, so the (p, ...) weights are freed before the
        # inverse FFT allocates (a view of weights[0] would keep them all alive)
        inverse_weight = weights[0].clamp(min=weight_floor).reciprocal_()
    del weights, patches_rfft
    if in_place:
        data *= inverse_weight
    else:
        data = data * inverse_weight
    del inverse_weight

    patches = _pruned_irfftn_crop(data, box_output, sidelength)
    del data
    if multiplier is not None:
        patches *= multiplier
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
    mask = edge_taper_mask(images.shape[-2:], width, device=images.device)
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
    max_memory_gb: float = _DEFAULT_MAX_MEMORY_GB,
    *,
    gridding_correction: bool = True,
    cos_tilt_weighting: bool = True,
    weight_floor: float = 2.0,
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
        `torch_cryo_image_models.preprocess_tilt_series_images`: plane subtraction,
        removal of the mean (no high- or low-pass by default) and central-crop
        normalization.
    edge_taper : float
        Width in output voxels over which each image's border is faded to the
        image mean (cosine), applied after preprocessing and also with
        `preprocess=False`. Without it each tilt's field-of-view edge is
        backprojected as a line through the tomogram. 0 turns it off.
    max_memory_gb : float
        Bound on the working memory of the subvolumes reconstructed at once;
        more than fit are reconstructed in chunks, with the same result. The
        images and the output come on top.
    gridding_correction : bool
        Divide the real-space result by sinc^2, which undoes the attenuation
        from linear interpolation in Fourier space. Turn it off for networks
        trained on uncorrected subvolumes, such as MissAlignment's.
    cos_tilt_weighting : bool
        Multiply each tilt by the cosine of its tilt angle, which
        down-weights the noisier high tilts, where the beam crosses more
        sample.
    weight_floor : float
        Each frequency is divided by the number of tilts that sample it (its
        insertion weight), or by `weight_floor` where that is larger. A higher
        floor damps the sparsely sampled high frequencies more. Use
        `cos_tilt_weighting=False, weight_floor=1.0` for networks trained on
        reconstructions without these weights, such as MissAlignment's.
    ctf_weighting : bool
        Weight the reconstruction by the CTF of the tilts, as Warp does, using
        the CTF parameters in `tilt_series.ctf`. Each subvolume's crops are
        multiplied by their CTF at the subvolume center
        (`torch_cryo_image_models.calculate_ctf_at_points`), inserted with `|CTF|`
        as weights and divided by the summed `|CTF|`: every frequency is the
        `|CTF|`-weighted average of the phase-flipped tilts. The contrast is
        inverted relative to the images (dark particles come back bright), which
        marks a CTF-weighted reconstruction, and the CTF amplitude is not
        deconvolved. `cos_tilt_weighting` and `weight_floor` apply as they do
        without CTF weighting. The CTF spreads a point over about
        `wavelength * defocus / resolution` (~100 Angstroms at 2 um defocus and
        4 Angstroms), and only what falls inside the crops (twice `sidelength`)
        is recovered, so `sidelength` times the output pixel spacing should be
        at least that spread.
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
    device = images.device
    input_pixel_spacing = tilt_series.pixel_spacing  # raises if unset
    if output_pixel_spacing is None:
        output_pixel_spacing = input_pixel_spacing
    images = _taper_field_of_view(
        images,
        edge_taper,
        input_pixel_spacing=input_pixel_spacing,
        output_pixel_spacing=output_pixel_spacing,
    )
    points_zyx = torch.as_tensor(_writable(points_zyx), device=device).float()
    points_zyx, ps = einops.pack([points_zyx], "* zyx")

    box_output, box_input = _padded_sizes(
        sidelength, input_pixel_spacing, output_pixel_spacing
    )
    prepared = _PaddedImages(images, box_input)
    rotation_matrices = _insertion_rotations(tilt_series)
    multiplier = (
        _inverse_gridding_correction(box_output, sidelength, device)
        if gridding_correction
        else None
    )

    chunk = _chunk_size(sidelength, max_memory_gb)
    out = [
        _reconstruct_patches(
            tilt_series,
            prepared,
            points_zyx[i : i + chunk],
            sidelength,
            box_output,
            rotation_matrices,
            multiplier,
            cos_tilt_weighting,
            weight_floor,
            output_pixel_spacing,
            ctf_weighting,
        )
        for i in range(0, len(points_zyx), chunk)
    ]
    patches = (
        torch.cat(out) if out else torch.zeros((0,) + (sidelength,) * 3, device=device)
    )
    [patches] = einops.unpack(patches, ps, "* d h w")
    return patches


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
    output_pixel_spacing: float | None = None,
    blend_margin: int | None = None,
    images: torch.Tensor | None = None,
    preprocess: bool = True,
    edge_taper: float = 16,
    max_memory_gb: float = _DEFAULT_MAX_MEMORY_GB,
    *,
    gridding_correction: bool = True,
    cos_tilt_weighting: bool = True,
    weight_floor: float = 2.0,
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
        `torch_cryo_image_models.preprocess_tilt_series_images`: plane subtraction,
        removal of the mean (no high- or low-pass by default) and central-crop
        normalization.
    edge_taper : float
        Width in output voxels over which each image's border is faded to the
        image mean (cosine), applied after preprocessing and also with
        `preprocess=False`. Without it each tilt's field-of-view edge is
        backprojected as a line through the tomogram. 0 turns it off.
    max_memory_gb : float
        Bound on the working memory of the patches reconstructed at once;
        patches are reconstructed in chunks that fit, with the same result.
        The images and the output volume come on top.
    gridding_correction : bool
        Divide the real-space result by sinc^2, which undoes the attenuation
        from linear interpolation in Fourier space. Turn it off for networks
        trained on uncorrected subvolumes, such as MissAlignment's.
    cos_tilt_weighting : bool
        Multiply each tilt by the cosine of its tilt angle, which
        down-weights the noisier high tilts, where the beam crosses more
        sample.
    weight_floor : float
        Each frequency is divided by the number of tilts that sample it (its
        insertion weight), or by `weight_floor` where that is larger. A higher
        floor damps the sparsely sampled high frequencies more. Use
        `cos_tilt_weighting=False, weight_floor=1.0` for networks trained on
        reconstructions without these weights, such as MissAlignment's.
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
    # the patch windows are separable and the patch centers lie on a regular
    # grid, so the summed blending weight is an outer product of three 1D sums
    # and never needs a volume of its own
    weight_z, weight_y, weight_x = (
        _summed_window_1d(window_1d, centers, half, n)
        for centers, n in ((z_centers, d), (y_centers, h), (x_centers, w))
    )

    box_output, box_input = _padded_sizes(
        patch_sidelength, pixel_spacing, output_pixel_spacing
    )
    prepared = _PaddedImages(images, box_input)
    rotation_matrices = _insertion_rotations(tilt_series)
    # gridding correction and blending window in one multiplier
    multiplier = (
        window_1d[:, None, None] * window_1d[None, :, None] * window_1d[None, None, :]
    )
    if gridding_correction:
        multiplier = multiplier * _inverse_gridding_correction(
            box_output, patch_sidelength, device
        )

    # accumulate on the compute device
    tomogram = torch.zeros(volume_shape, dtype=torch.float32, device=device)
    chunk = _chunk_size(patch_sidelength, max_memory_gb)
    for start in range(0, len(centers_flat), chunk):
        chunk_centers = centers_flat[start : start + chunk]
        patches = _reconstruct_patches(
            tilt_series,
            prepared,
            centers_ang_flat[start : start + chunk],
            patch_sidelength,
            box_output,
            rotation_matrices,
            multiplier,
            cos_tilt_weighting,
            weight_floor,
            output_pixel_spacing,
            ctf_weighting,
        )
        for patch, (cz, cy, cx) in zip(patches, chunk_centers, strict=True):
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
