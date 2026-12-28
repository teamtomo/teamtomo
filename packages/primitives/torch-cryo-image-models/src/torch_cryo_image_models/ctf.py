"""Defocus and CTFs at 3D positions in a tilt series.

The CTF parameters are `TiltSeries.ctf`, a `torch_ctf.CTF` whose fields are
scalars or one value per tilt; its docstring gives the units and the
astigmatism convention, and docs/ctf_conventions.md in this package the full
conventions.

`defocus_um[t]` is the defocus of tilt `t` at microscope z = 0, the height of
the stage origin (the tomogram centre, unless `stage2tomo` has a translation).
A point at height `z` (Angstroms, `TiltSeries.scope_z`, +z towards the electron
source) has defocus `defocus_um[t] - 1e-4 * z`: points further down the column
are further underfocus. The hand of the geometry decides the sign of this gradient, so
there is no separate handedness flag.

Dose weighting, B-factors (including `envelope_B`), odd aberrations (beam
tilt, odd Zernikes), anisotropic magnification and sample thickness are not
modelled.
"""

from typing import TYPE_CHECKING

import torch
from torch_ctf import calculate_ctf_2d

if TYPE_CHECKING:
    from torch_ctf import CTF

    from torch_cryo_image_models.tilt_series import TiltSeries

ANGSTROM_TO_MICROMETRE = 1e-4


def require_ctf(tilt_series: "TiltSeries") -> "CTF":
    """The CTF of a tilt series, or an error that says how to set it."""
    if tilt_series.ctf is None:
        raise ValueError(
            "TiltSeries.ctf is not set -> load the TiltSeries with "
            "from_warp_xml, or set tilt_series.ctf to a torch_ctf.CTF"
        )
    return tilt_series.ctf


def calculate_defocus_at_points(
    tilt_series: "TiltSeries",
    points_zyx: torch.Tensor,
) -> torch.Tensor:
    """Defocus of 3D points in every tilt, in micrometres.

    Parameters
    ----------
    tilt_series : TiltSeries
        Tilt series with `ctf` set.
    points_zyx : torch.Tensor
        `(n_points, 3)` positions in tomogram space, in Angstroms relative to
        the tomogram centre (as for `TiltSeries.project_points`).

    Returns
    -------
    defocus : torch.Tensor
        `(n_points, n_tilts)` defocus in micrometres, underfocus positive:
        `tilt_series.ctf.defocus_um - 1e-4 * tilt_series.scope_z(points)`.
    """
    ctf = require_ctf(tilt_series)
    z = tilt_series.scope_z(points_zyx)  # (n_points, n_tilts), Angstroms
    return ctf.defocus_um - ANGSTROM_TO_MICROMETRE * z


def calculate_defocus_gradient(tilt_series: "TiltSeries") -> torch.Tensor:
    """Change of defocus across each tilt image, as the geometry predicts it.

    The gradient of the defocus over the tomogram's central plane (z = 0), with
    respect to the detector position the plane projects to: what a linear
    defocus model fitted to each tilt image measures. It depends on the
    geometry only, not on `tilt_series.ctf`, and ignores `local_shifts` and
    `local_shifts_2d`. Turning the tilt axis by 180 degrees negates it, so
    comparing it with measured gradients tells `a` from `a - 180`, which common
    lines and tracking cannot.

    Parameters
    ----------
    tilt_series : TiltSeries
        The tilt-series geometry.

    Returns
    -------
    torch.Tensor
        `(n_tilts, 2)` gradient along detector `(y, x)` (rows, columns),
        dimensionless: micrometres of defocus per micrometre across the
        detector, underfocus positive. Its length is about `tan(tilt)`.
    """
    tomo2scope = tilt_series.stage2scope @ tilt_series.tomo2stage
    # on the plane z = 0, a step (dy, dx) changes the height by c . (dy, dx) and
    # the detector position by a @ (dy, dx); defocus falls by the height
    c = tomo2scope[:, 0, 1:3]
    a = (tilt_series.projection_matrices @ tilt_series.tomo2stage)[:, 1:3, 1:3]
    return -torch.linalg.solve(a.mT, c[..., None])[..., 0]


def calculate_ctf_at_points(
    tilt_series: "TiltSeries",
    points_zyx: torch.Tensor,
    image_shape: tuple[int, int],
    pixel_spacing: float | torch.Tensor,
    rfft: bool = True,
    fftshift: bool = False,
) -> torch.Tensor:
    """2D CTFs for the subtilts of 3D points, via torch-ctf.

    The CTF of each tilt image at each point: the defocus at the point
    (`calculate_defocus_at_points`) with that tilt's astigmatism and phase
    shift. Differentiable with respect to the points, the geometry and every
    tensor of `tilt_series.ctf`. `ctf.envelope_B` is not applied.

    Parameters
    ----------
    tilt_series : TiltSeries
        Tilt series with `ctf` set.
    points_zyx : torch.Tensor
        `(n_points, 3)` positions in tomogram space, in Angstroms relative to
        the tomogram centre.
    image_shape : tuple[int, int]
        `(h, w)` of the subtilt images, in pixels.
    pixel_spacing : float | torch.Tensor
        Pixel size of the subtilt images, in Angstroms.
    rfft : bool
        Return the non-redundant half `(h, w // 2 + 1)` of an rfft (default),
        or the full `(h, w)` fft layout.
    fftshift : bool
        Whether to fftshift the result (default False: DC at `[0, 0]`).

    Returns
    -------
    ctf : torch.Tensor
        `(n_points, n_tilts, h, w // 2 + 1)` (rfft) or `(n_points, n_tilts, h,
        w)` CTF values, in torch-ctf's sign convention (`-amplitude_contrast`
        at zero frequency).
    """
    defocus = calculate_defocus_at_points(tilt_series, points_zyx)
    return calculate_ctf_at_defocus(
        tilt_series, defocus, image_shape, pixel_spacing, rfft, fftshift
    )


def calculate_ctf_at_defocus(
    tilt_series: "TiltSeries",
    defocus: torch.Tensor,
    image_shape: tuple[int, int],
    pixel_spacing: float | torch.Tensor,
    rfft: bool = True,
    fftshift: bool = False,
) -> torch.Tensor:
    """2D CTFs of every tilt at given defocus values.

    `calculate_ctf_at_points` for a caller that already has the defocus, such as one
    that samples the range of a whole tomogram.

    Parameters
    ----------
    tilt_series : TiltSeries
        Tilt series with `ctf` set, for everything but the defocus.
    defocus : torch.Tensor
        `(n, n_tilts)` defocus in micrometres, underfocus positive.
    image_shape, pixel_spacing, rfft, fftshift
        As in `calculate_ctf_at_points`.

    Returns
    -------
    ctf : torch.Tensor
        `(n, n_tilts, h, w // 2 + 1)` (rfft) or `(n, n_tilts, h, w)` CTF values.
    """
    ctf = require_ctf(tilt_series)
    shape = defocus.shape

    def per_point_tilt(value: torch.Tensor) -> torch.Tensor:
        return torch.broadcast_to(value.to(defocus), shape)

    return calculate_ctf_2d(
        defocus=defocus,
        astigmatism=per_point_tilt(ctf.astigmatism_um),
        astigmatism_angle=per_point_tilt(ctf.astigmatism_angle_degrees),
        voltage=ctf.voltage_kev,
        spherical_aberration=ctf.spherical_aberration_mm,
        amplitude_contrast=ctf.amplitude_contrast_fraction,
        phase_shift=per_point_tilt(ctf.phase_shift_degrees),
        pixel_size=pixel_spacing,
        image_shape=image_shape,
        rfft=rfft,
        fftshift=fftshift,
    )
