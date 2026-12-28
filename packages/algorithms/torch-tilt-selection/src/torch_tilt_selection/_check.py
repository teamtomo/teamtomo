"""Compare measurements of tilt images with what the acquisition should give."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from torch_tilt_selection._robust import fit_robust_line, nanmedian, rolling_median
from torch_tilt_selection._transmission import path_length, specimen_tilt_angles

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch_tilt_selection._measure import TiltMeasurements

# the deviation from what is expected at which an image is bad
MAX_DARKNESS = 0.25  # log intensity
MAX_OCCLUDED_FRACTION = 0.05
MAX_CONTAMINATED_FRACTION = 0.10
MAX_ICY_FRACTION = 0.12
MAX_DISPLACEMENT = 0.10  # fraction of the shorter image side
MAX_SIGNAL_LOSS = 1.5  # log signal-to-noise ratio
MAX_SIGNAL_LOSS_IN_SERIES = 1.0
MAX_DIRECTIONALITY = 0.35  # fraction of the expected correlation
MAX_DEFOCUS_JUMP_UM = 0.4
MAX_CTF_TILT_ERROR_DEG = 20.0
MAX_CTF_CORRELATION_LOSS = 0.15
MAX_ASTIGMATISM_CHANGE_UM = 0.15

DEFOCUS_WINDOW = 7
# images this close to the limit are often bad too
BORDERLINE_SEVERITY = 0.7
MIN_USABLE_FRACTION = 0.5
GOOD_USABLE_FRACTION = 0.8


@dataclass
class SessionReference:
    """Signal expected of a good image, from `fit_reference()`.

    Both quantities change linearly with `1 / cos(tilt) - 1`, the extra path length
    through a tilted specimen relative to its thickness.

    Attributes
    ----------
    log_snr: tuple[float, float]
        Value at 0° and slope of the log signal-to-noise ratio at 100-40 Å.
    ctf_correlation: tuple[float, float]
        Value at 0° and slope of the correlation between power spectrum and CTF.
    """

    log_snr: tuple[float, float]
    ctf_correlation: tuple[float, float]


@dataclass
class TiltChecks:
    """How far each image of a tilt series is from what is expected.

    Each attribute is a `(tilt, )` tensor of severities: 0 is as expected, and an image
    fails the check at 1. Checks that could not be made are 0.

    Attributes
    ----------
    dark: torch.Tensor
        The whole image is darker than its tilt angle explains.
    occluded: torch.Tensor
        Something dense that is not part of the specimen covers part of the image.
    contaminated: torch.Tensor
        Part of the image has a much higher contrast than the rest.
    icy: torch.Tensor
        Part of the image has the contrast of crystalline ice.
    moved: torch.Tensor
        The image is shifted from all those at neighbouring tilt angles.
    weak: torch.Tensor
        The half images share too little signal.
    blurred: torch.Tensor
        The half images share too little signal along one direction.
    ctf: torch.Tensor
        The fitted CTF does not match the power spectrum or the acquisition geometry.
    astigmatic: torch.Tensor
        The astigmatism is unlike that of the rest of the tilt series.
    """

    dark: torch.Tensor
    occluded: torch.Tensor
    contaminated: torch.Tensor
    icy: torch.Tensor
    moved: torch.Tensor
    weak: torch.Tensor
    blurred: torch.Tensor
    ctf: torch.Tensor
    astigmatic: torch.Tensor

    @property
    def severity(self) -> torch.Tensor:
        """`(tilt, )` severity of the worst check of each image."""
        return torch.stack(list(vars(self).values())).amax(dim=0)

    @property
    def keep(self) -> torch.Tensor:
        """`(tilt, )` boolean mask, True for images that pass every check."""
        return self.severity < 1

    @property
    def failed(self) -> list[list[str]]:
        """Names of the checks that each image fails."""
        return [
            [name for name, severity in vars(self).items() if severity[i] >= 1]
            for i in range(len(self.dark))
        ]

    @property
    def verdict(self) -> Literal["use", "check", "exclude"]:
        """What to do with the tilt series as a whole.

        "exclude" if fewer than half of its images are kept, "use" if at least 80% are
        kept and are not borderline, otherwise "check".
        """
        if self.keep.float().mean() < MIN_USABLE_FRACTION:
            return "exclude"
        clearly_good = self.severity < BORDERLINE_SEVERITY
        if clearly_good.float().mean() >= GOOD_USABLE_FRACTION:
            return "use"
        return "check"


def fit_reference(measurements: Sequence[TiltMeasurements]) -> SessionReference:
    """Find the signal expected of a good image in a data collection session.

    Parameters
    ----------
    measurements: Sequence[TiltMeasurements]
        Measurements of tilt series with the same specimen, dose and microscope
        settings. A minority of bad images does not matter.

    Returns
    -------
    reference: SessionReference
        Reference for `check_tilts()`.
    """
    if not measurements:
        raise ValueError("need the measurements of at least one tilt series")
    extra_path = torch.cat([_extra_path(m).cpu() for m in measurements])
    log_snr = torch.cat([_log_snr(m).cpu() for m in measurements])
    ctf_correlation = torch.cat([m.ctf_correlation.cpu() for m in measurements])
    lines = [
        fit_robust_line(extra_path, values)[:2] for values in (log_snr, ctf_correlation)
    ]
    (snr_0, snr_slope), (ctf_0, ctf_slope) = lines
    return SessionReference(
        log_snr=(float(snr_0), float(snr_slope)),
        ctf_correlation=(float(ctf_0), float(ctf_slope)),
    )


def check_tilts(
    measurements: TiltMeasurements, reference: SessionReference | None = None
) -> TiltChecks:
    """Check each image of a tilt series against what the acquisition should give.

    Parameters
    ----------
    measurements: TiltMeasurements
        Measurements of the tilt series, from `measure_tilts()`.
    reference: SessionReference | None
        Signal expected of a good image, from `fit_reference()`. By default it is taken
        from the tilt series itself, which then cannot show that all its images are bad.

    Returns
    -------
    checks: TiltChecks
        Severity of each check for each image, on the device of `measurements`.
    """
    m = measurements
    if reference is None:
        reference = fit_reference([m])
    weak, blurred = _check_signal(m, reference)
    severities = {
        "dark": m.darkness / MAX_DARKNESS,
        "occluded": m.occluded_fraction / MAX_OCCLUDED_FRACTION,
        "contaminated": m.contaminated_fraction / MAX_CONTAMINATED_FRACTION,
        "icy": m.icy_fraction / MAX_ICY_FRACTION,
        "moved": m.displacement / MAX_DISPLACEMENT,
        "weak": weak,
        "blurred": blurred,
        "ctf": _check_ctf(m, reference),
        "astigmatic": (
            _distance_from_median(m.astigmatism) / MAX_ASTIGMATISM_CHANGE_UM
        ),
    }
    return TiltChecks(
        **{name: s.nan_to_num(nan=0.0).clamp(min=0) for name, s in severities.items()}
    )


def _check_signal(
    m: TiltMeasurements, reference: SessionReference
) -> tuple[torch.Tensor, torch.Tensor]:
    """Severity of a loss of signal, overall and along one direction."""
    expected = _expected(reference.log_snr, m)
    loss = expected - _log_snr(m)
    weak = torch.maximum(
        loss / MAX_SIGNAL_LOSS,
        (loss - nanmedian(loss)) / MAX_SIGNAL_LOSS_IN_SERIES,
    )
    expected_correlation = _correlation_from_log_snr(expected).clamp(min=0.05)
    directionality = _distance_from_median(m.half_correlation_harmonic)
    return weak, directionality / expected_correlation / MAX_DIRECTIONALITY


def _check_ctf(m: TiltMeasurements, reference: SessionReference) -> torch.Tensor:
    """Severity of a CTF fit that does not make sense."""
    order = m.tilt_angles.argsort(stable=True)
    defocus = m.defocus_um[order]
    defocus_jump = (defocus - rolling_median(defocus, DEFOCUS_WINDOW)).abs()
    specimen_tilts = specimen_tilt_angles(m.tilt_angles, m.pretilt_deg)
    severities = torch.stack(
        [
            defocus_jump[order.argsort()] / MAX_DEFOCUS_JUMP_UM,
            (m.ctf_tilt_deg - specimen_tilts.abs()).abs() / MAX_CTF_TILT_ERROR_DEG,
            (_expected(reference.ctf_correlation, m) - m.ctf_correlation)
            / MAX_CTF_CORRELATION_LOSS,
        ]
    )
    _, second_worst, worst = severities.nan_to_num(nan=0.0).sort(dim=0).values
    # a fit can fail on a good image, so if the half images show how much signal there
    # is, two of the three have to agree
    return torch.where(m.half_correlation.isnan(), worst, second_worst)


def _extra_path(m: TiltMeasurements) -> torch.Tensor:
    return path_length(specimen_tilt_angles(m.tilt_angles, m.pretilt_deg)) - 1


def _expected(line: tuple[float, float], m: TiltMeasurements) -> torch.Tensor:
    intercept, slope = line
    return intercept + slope * _extra_path(m)


def _log_snr(m: TiltMeasurements) -> torch.Tensor:
    """Log signal-to-noise ratio of the full images, from the halves' correlation."""
    correlation = m.half_correlation.clamp(0.005, 0.98)
    return (2 * correlation / (1 - correlation)).log()


def _correlation_from_log_snr(log_snr: torch.Tensor) -> torch.Tensor:
    """Correlation of the halves at a log signal-to-noise ratio of the full images."""
    return torch.sigmoid(log_snr - torch.log(torch.tensor(2.0)))


def _distance_from_median(z: torch.Tensor) -> torch.Tensor:
    """Distance of `(n, )` complex values from their median."""
    return torch.hypot(z.real - nanmedian(z.real), z.imag - nanmedian(z.imag))
