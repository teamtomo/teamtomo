"""Measure the physical quantities that tell a bad tilt image from a good one."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch_ctf_estimation import OpticalParams

from torch_tilt_selection._ctf import fit_ctf
from torch_tilt_selection._device import default_device
from torch_tilt_selection._geometry import (
    foreign_fraction,
    neighbour_displacement,
    prepare_for_alignment,
)
from torch_tilt_selection._half_correlation import (
    FREQUENCY_BAND_ANGSTROMS,
    correlate_half_images,
)
from torch_tilt_selection._ice import ice_fraction
from torch_tilt_selection._robust import nanmedian
from torch_tilt_selection._transmission import (
    DARK_DEPTH,
    contaminated_fraction,
    extra_optical_depth,
    fit_beer_lambert,
    specimen_tilt_angles,
)

BINNED_SIZE = 256
MIN_TILTS = 3


@dataclass
class TiltMeasurements:
    """Measurements of the images of one tilt series, from `measure_tilts()`.

    Quantities that could not be measured are NaN.

    Attributes
    ----------
    tilt_angles: torch.Tensor
        `(tilt, )` stage tilt angles in degrees.
    pretilt_deg: float
        Stage tilt angle in degrees at which the specimen is perpendicular to the beam,
        from how the intensity changes with tilt.
    darkness: torch.Tensor
        `(tilt, )` how much lower the log of the median intensity is than expected
        from the path length through the specimen.
    occluded_fraction: torch.Tensor
        `(tilt, )` fraction of the image covered by something dense that is not part of
        the specimen, such as a grid bar.
    contaminated_fraction: torch.Tensor
        `(tilt, )` fraction of the image with a much higher contrast than the rest of
        it, beyond the median of the tilt series.
    icy_fraction: torch.Tensor
        `(tilt, )` fraction of the image with the contrast of crystalline ice, beyond
        the usual level of the tilt series.
    displacement: torch.Tensor
        `(tilt, )` smallest shift to an image at a neighbouring tilt angle, as a
        fraction of the shorter image side.
    half_correlation: torch.Tensor
        `(tilt, )` Fourier ring correlation of the half images at 100-40 Å.
    half_correlation_harmonic: torch.Tensor
        `(tilt, )` complex amplitude of its variation with direction.
    ctf_correlation: torch.Tensor
        `(tilt, )` correlation between the power spectrum and the fitted CTF.
    defocus_um: torch.Tensor
        `(tilt, )` defocus in µm.
    ctf_tilt_deg: torch.Tensor
        `(tilt, )` tilt of the specimen in degrees, from the defocus gradient.
    astigmatism: torch.Tensor
        `(tilt, )` complex astigmatism in µm, with twice its angle as the phase.
    """

    tilt_angles: torch.Tensor
    pretilt_deg: float
    darkness: torch.Tensor
    occluded_fraction: torch.Tensor
    contaminated_fraction: torch.Tensor
    icy_fraction: torch.Tensor
    displacement: torch.Tensor
    half_correlation: torch.Tensor
    half_correlation_harmonic: torch.Tensor
    ctf_correlation: torch.Tensor
    defocus_um: torch.Tensor
    ctf_tilt_deg: torch.Tensor
    astigmatism: torch.Tensor


def measure_tilts(
    images: torch.Tensor,
    tilt_angles: torch.Tensor,
    tilt_axis_angle: float,
    pixel_spacing: float,
    *,
    half_images: tuple[torch.Tensor, torch.Tensor] | None = None,
    voltage_kev: float = 300.0,
    spherical_aberration_mm: float = 2.7,
    amplitude_contrast_fraction: float = 0.07,
    device: torch.device | str | None = None,
) -> TiltMeasurements:
    """Measure each image of a tilt series, for `check_tilts()`.

    Parameters
    ----------
    images: torch.Tensor
        `(tilt, h, w)` motion-corrected tilt images, in any order, not aligned,
        filtered or normalized: intensities must be proportional to electron counts.
    tilt_angles: torch.Tensor
        `(tilt, )` stage tilt angles in degrees.
    tilt_axis_angle: float
        Tilt axis angle in degrees, as in `torch_tiltxcorr.tiltxcorr()`.
    pixel_spacing: float
        Pixel spacing of `images` in Å.
    half_images: tuple[torch.Tensor, torch.Tensor] | None
        Two `(tilt, h, w)` stacks, averages of the even and of the odd frames of each
        image. Without them, signal loss and blur are not measured.
    voltage_kev: float
        Acceleration voltage in kV.
    spherical_aberration_mm: float
        Spherical aberration in mm.
    amplitude_contrast_fraction: float
        Amplitude contrast as a fraction.
    device: torch.device | str | None
        Device to run on. Defaults to CUDA, then MPS, then CPU. Full-size images are
        moved there one at a time.

    Returns
    -------
    measurements: TiltMeasurements
        One value per image for each quantity, on the device of `images`.
    """
    tilt_angles = torch.as_tensor(tilt_angles, dtype=torch.float32)
    _check_input(images, tilt_angles, pixel_spacing, half_images)
    device = default_device() if device is None else torch.device(device)
    optical_params = OpticalParams(
        pixel_spacing_angstroms=pixel_spacing,
        voltage_kev=voltage_kev,
        spherical_aberration_mm=spherical_aberration_mm,
        amplitude_contrast_fraction=amplitude_contrast_fraction,
    )

    n = len(images)
    binned, ctf_fits = [], []
    correlation = torch.full((n,), torch.nan, device=device)
    harmonic = torch.full((n,), torch.nan, device=device, dtype=torch.complex64)
    for i in range(n):
        image = images[i].to(device).float()
        binned.append(_bin(image))
        ctf_fits.append(fit_ctf(image, optical_params))
        if half_images is not None:
            even, odd = (half[i].to(device).float() for half in half_images)
            correlation[i], harmonic[i] = correlate_half_images(
                even, odd, pixel_spacing
            )

    pretilt, per_tilt = _measure_binned(
        torch.stack(binned), tilt_angles.to(device), tilt_axis_angle
    )
    ctf = [
        torch.tensor(values).to(images.device) for values in zip(*ctf_fits, strict=True)
    ]
    return TiltMeasurements(
        tilt_angles=tilt_angles.to(images.device),
        pretilt_deg=pretilt,
        half_correlation=correlation.to(images.device),
        half_correlation_harmonic=harmonic.to(images.device),
        ctf_correlation=ctf[0],
        defocus_um=ctf[1],
        ctf_tilt_deg=ctf[2],
        astigmatism=ctf[3],
        **{name: values.to(images.device) for name, values in per_tilt.items()},
    )


def _measure_binned(
    images: torch.Tensor, tilt_angles: torch.Tensor, tilt_axis_angle: float
) -> tuple[float, dict[str, torch.Tensor]]:
    """Pre-tilt, and the measurements that only need binned images, by name."""
    order = tilt_angles.argsort(stable=True)
    images, tilt_angles = images[order], tilt_angles[order]
    medians = images.flatten(1).quantile(0.5, dim=-1)
    typical = medians.median()
    if typical <= 0:
        raise ValueError(
            "images must have intensities proportional to electron counts, but the "
            "median of most of them is not positive"
        )
    images = images / typical
    log_intensity = (medians / typical).clamp(min=1e-6).log()
    expected, pretilt = fit_beer_lambert(log_intensity, tilt_angles)
    specimen_tilts = specimen_tilt_angles(tilt_angles, pretilt)

    depth = extra_optical_depth(images, log_intensity, expected, specimen_tilts)
    dark_fraction = (depth > DARK_DEPTH).float().mean(dim=(-2, -1))
    aligned = prepare_for_alignment(images)
    foreign = foreign_fraction(depth, aligned, specimen_tilts, tilt_axis_angle)
    # dense regions of the specimen are dark in nearly every image
    occluded = torch.minimum(
        (dark_fraction - dark_fraction.quantile(0.2)).clamp(min=0), foreign
    )
    # as is the contrast of gold fiducials
    contaminated = contaminated_fraction(images, depth)
    contaminated = (contaminated - nanmedian(contaminated)).clamp(min=0)
    icy = ice_fraction(images)
    per_tilt = {
        "darkness": expected - log_intensity,
        "occluded_fraction": occluded,
        "contaminated_fraction": contaminated,
        "icy_fraction": (icy - icy.quantile(0.2)).clamp(min=0),
        "displacement": neighbour_displacement(
            aligned, specimen_tilts, tilt_axis_angle
        ),
    }
    unsort = order.argsort()
    return pretilt, {name: values[unsort] for name, values in per_tilt.items()}


def _bin(image: torch.Tensor) -> torch.Tensor:
    """Average an `(h, w)` image so that its shorter side is 256 to 511 pixels."""
    binning = min(image.shape) // BINNED_SIZE
    return F.avg_pool2d(image[None], binning)[0]


def _check_input(
    images: torch.Tensor,
    tilt_angles: torch.Tensor,
    pixel_spacing: float,
    half_images: tuple[torch.Tensor, torch.Tensor] | None,
) -> None:
    if images.ndim != 3:
        raise ValueError(
            f"images must be (tilt, h, w), got shape {tuple(images.shape)}"
        )
    if len(images) < MIN_TILTS:
        raise ValueError(f"need at least {MIN_TILTS} images, got {len(images)}")
    if min(images.shape[-2:]) < BINNED_SIZE:
        raise ValueError(
            f"images must be at least {BINNED_SIZE} pixels wide and high, got "
            f"{tuple(images.shape[-2:])}"
        )
    if tilt_angles.shape != images.shape[:1]:
        raise ValueError(
            f"need one tilt angle for each of the {len(images)} images, got shape "
            f"{tuple(tilt_angles.shape)}"
        )
    if any(half.shape != images.shape for half in half_images or ()):
        raise ValueError("half_images must have the same shape as images")
    finest = FREQUENCY_BAND_ANGSTROMS[1]
    if 2 * pixel_spacing > finest:
        raise ValueError(
            f"images must resolve {finest:.0f} Å, got a pixel spacing of "
            f"{pixel_spacing} Å"
        )
