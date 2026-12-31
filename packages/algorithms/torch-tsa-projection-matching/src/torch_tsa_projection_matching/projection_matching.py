"""Marker-free tilt-series alignment by projection matching."""

import math
import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch_grid_utils import edge_taper_mask
from torch_cryo_image_models import TiltSeries, preprocess_tilt_series_images

from torch_tsa_projection_matching.backprojection import (
    affine_projection,
    backproject,
)
from torch_tsa_projection_matching.reprojection import SlabReprojector


_PREPROCESS_BATCH = 8


@dataclass
class ProjectionMatchingResult:
    """Result of `align_by_projection_matching`.

    Attributes
    ----------
    tilt_series : TiltSeries
        A new `TiltSeries` with the refined per-tilt shifts.
    slab : tuple[float, float]
        `(z_center, thickness)` in Angstroms of the slab reconstructed for
        matching.
    shift_updates : torch.Tensor
        `(n_iterations, n_tilts, 2)` yx shift applied at each iteration, in
        Angstroms.
    correlation : torch.Tensor
        `(n_tilts, )` normalized cross-correlation of each image with the
        reprojection of the lower tilts' reconstruction, at the final sweep
        (1 for the reference tilt closest to 0).
    """

    tilt_series: TiltSeries
    slab: tuple[float, float]
    shift_updates: torch.Tensor
    correlation: torch.Tensor


def align_by_projection_matching(
    images: torch.Tensor,
    tilt_series: TiltSeries,
    thickness: float,
    lowpass_angstroms: float | None = None,
    highpass_angstroms: float = 800.0,
    n_iterations: int = 5,
    max_shift: float | None = None,
    tolerance: float = 0.05,
    fit_slab: bool = True,
    preprocess: bool = True,
) -> ProjectionMatchingResult:
    """Refine per-tilt shifts by matching each tilt to a reprojection.

    Projection matching, the fine-alignment approach of AreTomo. Each sweep
    works outwards from the tilt closest to 0: every other tilt, in order of
    increasing tilt angle, is cross-correlated with the projection, at its own
    geometry, of the tomogram of the lower tilts, and its shift is updated by
    the correlation peak before the next tilt is matched. Sweeps repeat until
    the updates are below `tolerance` pixels.

    Matching against the lower tilts only anchors the alignment at 0
    degrees. Matching each tilt against all the other tilts instead lets the
    alignment drift by tens of Angstroms over successive sweeps on real data.

    The tomogram is a weighted backprojection in real space (ramp filter
    perpendicular to the tilt axis), whose projections are computed straight
    from the images (`SlabReprojector`). A rigid translation of the tomogram
    does not change the projections; the part of each sweep's updates that
    only moves the tomogram is removed, so the tomogram stays where the
    starting geometry put it.

    Parameters
    ----------
    images : torch.Tensor
        `(n_tilts, h, w)` tilt images in the order of
        `tilt_series.tilt_angles`. Work at low resolution: about 20 A pixels.
    tilt_series : TiltSeries
        Starting geometry, e.g. from `torch_tiltxcorr.tiltxcorr`.
        `tilt_series.pixel_spacing` must be the pixel spacing of `images`;
        the tomogram uses the same spacing.
    thickness : float
        Thickness in Angstroms of the slab searched for the specimen (with
        `fit_slab`), or of the slab reconstructed for matching.
    lowpass_angstroms : float | None
        Low-pass filter for reconstruction and correlation, in Angstroms.
        Defaults to 4 pixels.
    highpass_angstroms : float
        High-pass filter, in Angstroms.
    n_iterations : int
        Maximum number of sweeps.
    max_shift : float | None
        Largest shift update per sweep, in Angstroms. Defaults to a quarter
        of the shorter image side.
    tolerance : float
        Stop when the largest update is below this many pixels.
    fit_slab : bool
        At every sweep, find the specimen within `thickness` with the current
        geometry (the depths at which the images agree, plus a 10 nm margin)
        and match within that slab only. `thickness` only bounds the search; a
        warning is given if the slab found at the end reaches its edge. A slab
        much thicker than the specimen weakens the 3D constraint; one thinner
        than the specimen biases it.
    preprocess : bool
        Subtract a background plane, band-pass filter and normalize the
        images first (`torch_cryo_image_models.preprocess_tilt_series_images`).

    Returns
    -------
    ProjectionMatchingResult
        The refined geometry, the shift updates and the final correlations.
    """
    n_tilts, h, w = images.shape
    device = images.device
    spacing = tilt_series.pixel_spacing
    if lowpass_angstroms is None:
        lowpass_angstroms = 4 * spacing
    if max_shift is None:
        max_shift = 0.25 * min(h, w) * spacing
    lowpass = min(0.5, spacing / lowpass_angstroms)
    if preprocess:
        highpass = min(0.25, spacing / highpass_angstroms)
        images = torch.cat(  # a few images at a time: the filter pads them
            [
                preprocess_tilt_series_images(
                    batch,
                    low=highpass,
                    high=lowpass,
                    falloff=min(0.02, highpass),  # wider would pass the mean
                )
                for batch in images.split(_PREPROCESS_BATCH)
            ]
        )
    mask = edge_taper_mask((h, w), width=(0.1 * h, 0.1 * w), device=device)
    weighted = _ramp_filter(images * mask, tilt_series, lowpass)
    slab = (0.0, float(thickness))
    band_passed = _specimen_band(weighted, spacing) if fit_slab else None

    geometry = tilt_series.copy()
    matrices, _ = affine_projection(geometry)
    reprojector = SlabReprojector(
        weighted, matrices, geometry.tilt_axis_angle.expand(n_tilts), spacing
    )
    matcher = _Matcher(images * mask, lowpass, max_shift / spacing)
    order = torch.argsort(geometry.tilt_angles.abs())
    updates = []
    correlation = torch.ones(n_tilts, device=device)
    for _ in range(n_iterations):
        if fit_slab:  # re-found with the current geometry at every sweep
            slab = _fit_slab(band_passed, geometry, thickness)
        _, offsets = affine_projection(geometry)
        shifts = torch.zeros(n_tilts, 2, device=device)
        # the tilt closest to 0 is the reference
        for k, t in enumerate(order.tolist()[1:], start=1):
            reprojection = reprojector.project(t, order[:k], offsets + shifts, slab)
            shift_px, correlation[t] = matcher.match(t, reprojection * mask)
            shifts[t] = shift_px * spacing
        shifts = _remove_tomogram_translation(shifts, matrices)
        geometry.sample_translations = geometry.sample_translations + shifts
        updates.append(shifts)
        if shifts.abs().max() < tolerance * spacing:
            break
    z_center, slab_thickness = slab
    if fit_slab and abs(z_center) + slab_thickness / 2 >= thickness / 2:
        warnings.warn(
            f"the specimen reaches the edge of the {thickness:.0f} A searched for it:"
            " increase thickness",
            stacklevel=2,
        )
    return ProjectionMatchingResult(
        tilt_series=geometry,
        slab=slab,
        shift_updates=torch.stack(updates),
        correlation=correlation,
    )


def _fit_slab(
    band_passed: torch.Tensor,
    tilt_series: TiltSeries,
    thickness: float,
    margin: float = 100.0,
) -> tuple[float, float]:
    """Z center and thickness of the specimen in the central `thickness` Angstroms.

    Where there is specimen, the images agree: their backprojections add up in
    phase, and the tomogram has more power than the images it sums have
    together. Where there is none they are unrelated and the two are equal, so
    this excess is 0 outside the specimen however many images reach that depth.
    The power of the tomogram alone is not: it follows the number of images that
    reach a point, which falls with depth and across the tilt axis.

    The slab is where the excess is above half the specimen's level, in any of
    three strips across the tilt axis of the central region, plus `margin` on
    each side. The level is the peak along z of the median over blocks along the
    axis: single strong objects such as gold beads do not set it, but the slab
    includes them.

    This needs a sample of a slice, not all of it, so the tomogram is only
    backprojected at points 40 A apart (closer in small images) in slices 20 A
    apart, from the images of `_specimen_band`. Every length is in Angstroms, so
    the measurement is the same at any pixel spacing.
    """
    spacing = tilt_series.pixel_spacing
    h, w = band_passed.shape[-2:]
    slice_step, point_step = 20.0, min(40.0, min(h, w) * spacing / 50)
    device = band_passed.device
    matrices, offsets = affine_projection(tilt_series)
    axis = math.radians(float(tilt_series.tilt_axis_angle.float().mean()))
    # the length of the tilt axis, along (-sin a, cos a) in xy, in the images
    along = h * abs(math.cos(axis)) + w * abs(math.sin(axis))
    # half of it and 60% of the longer image side across it
    extents = thickness, 0.5 * along * spacing, 0.6 * max(h, w) * spacing
    z, y, x = (
        (torch.arange(n, device=device).float() - n // 2) * step
        for n, step in (
            (max(1, round(extent / step)), step)
            for extent, step in zip(
                extents, (slice_step, point_step, point_step), strict=True
            )
        )
    )
    points = torch.stack(torch.meshgrid(z, y, x, indexing="ij"), dim=-1)
    center = torch.tensor([h // 2, w // 2], device=device)
    tomogram = torch.zeros(points.shape[:3], device=device)
    image_power = torch.zeros_like(tomogram)
    for image, matrix, offset in zip(band_passed, matrices, offsets, strict=True):
        positions = (points @ matrix.T + offset) / spacing + center
        values = backproject(image, positions)
        tomogram += values
        image_power += values**2

    d = len(z)
    smooth = 2 * round(50.0 / slice_step) + 1  # slices over 100 A
    excess_power = tomogram**2 - image_power
    lows, highs = [], []
    for strip in torch.tensor_split(excess_power, 3, dim=2):
        blocks = torch.tensor_split(strip, 9, dim=1)
        excess = F.avg_pool1d(
            torch.stack([block.mean(dim=(1, 2)) for block in blocks]),
            smooth,
            stride=1,
            padding=smooth // 2,
            count_include_pad=False,
        )
        threshold = 0.5 * excess.median(dim=0).values.max()
        profile = excess.mean(dim=0)
        above = torch.nonzero(profile >= threshold.minimum(profile.max()))[:, 0]
        lows.append(int(above.min()))
        highs.append(int(above.max()))
    half = thickness / 2
    low = max((min(lows) - d // 2) * slice_step - margin, -half)
    high = min((max(highs) - d // 2) * slice_step + margin, half)
    return (low + high) / 2, high - low


def _specimen_band(images: torch.Tensor, pixel_spacing: float) -> torch.Tensor:
    """Band-pass images to 15-60 A, where the specimen stands out from the noise.

    A blur with sigma 15 A minus one with sigma 60 A, never finer than 0.75 and
    3 pixels. The filter is isotropic, so by the central slice theorem a
    backprojection of the filtered images is the filtered backprojection.
    """
    h, w = images.shape[-2:]
    fy = torch.fft.fftfreq(h, device=images.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=images.device)[None, :]
    fine, coarse = (
        torch.exp(-2 * (math.pi * sigma) ** 2 * (fy**2 + fx**2))
        for sigma in (max(0.75, 15.0 / pixel_spacing), max(3.0, 60.0 / pixel_spacing))
    )
    return torch.fft.irfft2(torch.fft.rfft2(images) * (fine - coarse), s=(h, w))


class _Matcher:
    """Finds the shift from a reprojection to each image by cross-correlation.

    The images' spectra are computed once. Nothing is copied to the host, so
    on a GPU the whole sweep is queued without waiting.
    """

    def __init__(self, images: torch.Tensor, lowpass: float, max_shift: float) -> None:
        _, h, w = images.shape
        device = images.device
        # padding by the largest shift keeps the ends from wrapping onto each other
        self.reach = math.floor(max_shift) + 1
        self.shape = _fft_size(h + self.reach), _fft_size(w + self.reach)
        images = images - images.mean(dim=(1, 2), keepdim=True)
        self.energy = (images**2).sum(dim=(1, 2))
        fy = torch.fft.fftfreq(self.shape[0], device=device)[:, None]
        fx = torch.fft.rfftfreq(self.shape[1], device=device)[None, :]
        self.spectra = torch.fft.rfft2(images, s=self.shape)
        self.spectra *= torch.sqrt(fy**2 + fx**2) <= lowpass
        lags = torch.arange(-self.reach, self.reach + 1, device=device)
        self.too_far = lags[:, None] ** 2 + lags[None, :] ** 2 > max_shift**2

    def match(
        self, tilt: int, reprojection: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shift (px) that moves `reprojection` onto image `tilt`, and the peak NCC."""
        reprojection = reprojection - reprojection.mean()
        spectrum = torch.fft.rfft2(reprojection, s=self.shape)
        correlation = torch.fft.irfft2(
            self.spectra[tilt] * spectrum.conj(), s=self.shape
        )
        n = 2 * self.reach + 1  # lags -reach to reach
        correlation = torch.roll(correlation, (self.reach, self.reach), dims=(0, 1))
        correlation = correlation[:n, :n]
        norm = torch.sqrt(self.energy[tilt] * (reprojection**2).sum())
        correlation = correlation / norm.clamp(min=1e-12)
        # allowed lags are at least one away from the border: both neighbors exist
        peak = correlation.masked_fill(self.too_far, -torch.inf).argmax()
        lag = torch.stack([peak // n, peak % n]) - self.reach
        steps = torch.tensor([n, 1], device=peak.device)
        values = correlation.reshape(-1)
        before, after = values[peak - steps], values[peak + steps]
        return lag + _vertex(before, values[peak], after), values[peak]


def _vertex(
    before: torch.Tensor, peak: torch.Tensor, after: torch.Tensor
) -> torch.Tensor:
    """Offset of the vertex of the parabola through a peak and its neighbors."""
    curvature = before - 2 * peak + after
    flat = curvature.abs() < 1e-12
    offset = 0.5 * (before - after) / torch.where(flat, 1.0, curvature)
    return torch.where(flat, 0.0, offset).clamp(-0.5, 0.5)


def _fft_size(n: int) -> int:
    """Smallest even size of at least `n` with no prime factor above 5."""
    size = n + n % 2
    while True:
        rest = size
        for prime in (2, 3, 5):
            while rest % prime == 0:
                rest //= prime
        if rest == 1:
            return size
        size += 2


def _ramp_filter(
    images: torch.Tensor, tilt_series: TiltSeries, lowpass: float
) -> torch.Tensor:
    """Ramp filter perpendicular to the tilt axis, with a cosine low-pass."""
    _, h, w = images.shape
    device = images.device
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, device=device)[None, :]
    axis = torch.deg2rad(tilt_series.tilt_axis_angle.to(device).float())
    if axis.ndim == 0:
        axis = axis.expand(len(images))
    # the tilt axis points along (-sin a, cos a) in (x, y): the perpendicular
    # is (cos a, sin a)
    radius = torch.sqrt(fy**2 + fx**2)
    envelope = torch.where(
        radius <= lowpass, 0.5 * (1 + torch.cos(math.pi * radius / lowpass)), 0.0
    )
    filtered = torch.empty_like(images)
    for t in range(len(images)):  # one image at a time: the weights differ
        perpendicular = (fx * torch.cos(axis[t]) + fy * torch.sin(axis[t])).abs()
        weights = (perpendicular + 1.0 / max(h, w)) * envelope
        filtered[t] = torch.fft.irfft2(torch.fft.rfft2(images[t]) * weights, s=(h, w))
    return filtered


def _remove_tomogram_translation(
    shifts: torch.Tensor, matrices: torch.Tensor
) -> torch.Tensor:
    """Remove the part of per-tilt shifts that a tomogram translation explains."""
    # to the CPU first: MPS has no float64
    a = matrices.reshape(-1, 3).cpu().double()
    b = shifts.reshape(-1, 1).cpu().double()
    t = torch.linalg.lstsq(a, b).solution
    rigid = (a @ t).reshape(shifts.shape)
    return shifts - rigid.to(shifts.dtype).to(shifts.device)
