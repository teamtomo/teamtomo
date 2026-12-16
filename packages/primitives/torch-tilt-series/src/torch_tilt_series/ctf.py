"""Defocus and CTFs at 3D positions in a tilt series.

The CTF parameters are fields of `TiltSeries` (see its docstring and
docs/ctf_conventions.md in this package):

- `defocus` and `astigmatism` in micrometres (as torch-ctf); geometry stays
  in Angstroms
- defocus > 0 is underfocus
- `astigmatism` is `(defocus_u - defocus_v) / 2` and may be negative, which is
  the same as the positive value at angle + 90 degrees
- `astigmatism_angle`, in degrees, is the direction of `defocus_u` in the
  detector frame: 0 along x (the last image axis, columns), positive angles
  towards +y (the row axis, increasing row index)
- `phase_shift` in degrees, `voltage` in kV, `spherical_aberration` in mm,
  `amplitude_contrast` a fraction
- `defocus[t]` is the defocus of tilt `t` at microscope z = 0, the plane
  through the tilt axis and the tomogram centre. A point at height `z`
  (Angstroms, `TiltSeries.scope_z`, +z towards the electron source) has
  defocus `defocus[t] - 1e-4 * z`: points further down the column are further
  underfocus. The hand of the geometry decides the sign of the gradient; there
  is no separate handedness flag.
- the rendered CTF follows torch-ctf: `sin(chi)`, `-amplitude_contrast` at
  zero frequency, dark particles at underfocus (the negative of RELION's
  CTF)

Dose weighting, B-factors, odd aberrations (beam tilt, odd Zernikes),
anisotropic magnification and sample thickness are not modelled.
"""

from typing import TYPE_CHECKING

import torch
from torch_ctf import calculate_ctf_2d

if TYPE_CHECKING:
    from torch_tilt_series.tilt_series import TiltSeries

ANGSTROM_TO_MICROMETRE = 1e-4


def _require(tilt_series: "TiltSeries", *names: str) -> list[torch.Tensor]:
    missing = [name for name in names if getattr(tilt_series, name) is None]
    if missing:
        raise ValueError(
            f"TiltSeries CTF parameter(s) not set: {', '.join(missing)} -> load "
            "the TiltSeries with from_warp_xml, or set them on the TiltSeries"
        )
    return [getattr(tilt_series, name) for name in names]


def calculate_defocus_at_points(
    tilt_series: "TiltSeries",
    points_zyx: torch.Tensor,
) -> torch.Tensor:
    """Defocus of 3D points in every tilt, in micrometres.

    Parameters
    ----------
    tilt_series : TiltSeries
        Tilt series with `defocus` set.
    points_zyx : torch.Tensor
        `(n_points, 3)` positions in tomogram space, in Angstroms relative to
        the tomogram centre (as for `TiltSeries.project_points`).

    Returns
    -------
    defocus : torch.Tensor
        `(n_points, n_tilts)` defocus in micrometres, underfocus positive:
        `tilt_series.defocus - 1e-4 * tilt_series.scope_z(points)`.
    """
    (defocus,) = _require(tilt_series, "defocus")
    z = tilt_series.scope_z(points_zyx)  # (n_points, n_tilts), Angstroms
    return defocus - ANGSTROM_TO_MICROMETRE * z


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
    shift (zero when not set). Differentiable with respect to the points, the
    geometry and every CTF tensor of the tilt series.

    Parameters
    ----------
    tilt_series : TiltSeries
        Tilt series with `defocus`, `voltage`, `spherical_aberration` and
        `amplitude_contrast` set.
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
    voltage, spherical_aberration, amplitude_contrast = _require(
        tilt_series, "voltage", "spherical_aberration", "amplitude_contrast"
    )
    defocus = calculate_defocus_at_points(tilt_series, points_zyx)
    shape = defocus.shape  # (n_points, n_tilts)

    def per_point_tilt(value: torch.Tensor | None) -> torch.Tensor:
        if value is None:
            return defocus.new_zeros(shape)
        return torch.broadcast_to(value, shape)

    return calculate_ctf_2d(
        defocus=defocus,
        astigmatism=per_point_tilt(tilt_series.astigmatism),
        astigmatism_angle=per_point_tilt(tilt_series.astigmatism_angle),
        voltage=voltage,
        spherical_aberration=spherical_aberration,
        amplitude_contrast=amplitude_contrast,
        phase_shift=per_point_tilt(tilt_series.phase_shift),
        pixel_size=pixel_spacing,
        image_shape=image_shape,
        rfft=rfft,
        fftshift=fftshift,
    )
