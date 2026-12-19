"""Pydantic models for CTF estimation inputs (optics, fitting, laser)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Callable


class OpticalParams(BaseModel):
    """Optical parameters: pixel spacing, voltage, Cs, amplitude contrast."""

    # a misspelt or removed field (e.g. target_pixel_spacing_angstroms) must not be
    # dropped silently
    model_config = ConfigDict(extra="forbid")

    pixel_spacing_angstroms: float
    voltage_kev: float = 300.0
    spherical_aberration_mm: float = 2.7
    amplitude_contrast_fraction: float = 0.07


class _EarlyStoppingMixin(BaseModel):
    """Plateau-style early stopping for Adam loops. Off by default."""

    early_stopping: bool = False
    early_stopping_patience: int = Field(default=5, ge=1)
    early_stopping_window_size: int = Field(default=3, ge=1)
    early_stopping_tolerance: float = 1e-5

    def build_early_stopper(self) -> Callable[[float], bool] | None:
        """Return a stateful early-stopping callable, or None if disabled."""
        if not self.early_stopping:
            return None
        from torch_ctf_estimation.utils.early_stopping import make_early_stopper

        return make_early_stopper(
            patience=self.early_stopping_patience,
            window_size=self.early_stopping_window_size,
            tolerance=self.early_stopping_tolerance,
        )


class CTFFittingParams(_EarlyStoppingMixin):
    """CTF fitting parameters (defocus grid, frequency range, patch size, etc.)."""

    # e.g. the removed patch_sidelength (pixels) must not be dropped silently
    model_config = ConfigDict(extra="forbid")

    defocus_grid_resolution: tuple[int, int, int]
    frequency_fit_range_angstroms: tuple[float, float]
    defocus_range_microns: tuple[float, float] | None = Field(
        default=None,
        description=(
            "Defocus bounds in µm for 1D/2D fitting. Default (0, 10) when unset. "
            "Equal values, e.g. (2.5, 2.5), fix defocus without optimising it."
        ),
    )
    phase_shift_range_degrees: tuple[float, float] | None = Field(
        default=None,
        description=(
            "Phase shift bounds in degrees for 1D/2D fitting. Default (0, 180) "
            "when unset. Equal values, e.g. (45.0, 45.0), use a known fixed phase "
            "(overrides optimize_phase_shift)."
        ),
    )
    patch_sidelength_angstroms: float = Field(
        default=768.0,
        description=(
            "Side length of the square patches in Å. Images are downsampled so that "
            "Nyquist sits at the high-resolution limit of the fit range, and the "
            "patches cover this area whatever that limit. Negative: fit the whole "
            "image as one patch."
        ),
    )
    debug: bool = False
    optimize_astigmatism: bool = True
    astigmatism_search: bool = Field(
        default=True,
        description=(
            "Grid-search astigmatism and angle on the patch-mean spectrum (defocus "
            "fixed at the 1D estimate) and start every 2D fit there, with the small "
            "steps below. If False, the 2D fits start at 1,000 A of "
            "defocus_u - defocus_v with 1,000 A steps, which collapses onto the "
            "astigmatism floor whenever the true value is smaller."
        ),
    )
    astigmatism_search_max_angstroms: float = Field(
        default=5000.0,
        gt=0.0,
        description="Largest defocus_u - defocus_v (A) the search covers.",
    )
    astigmatism_search_step_angstroms: float = Field(
        default=50.0,
        gt=0.0,
        description=(
            "Coarse search step for defocus_u - defocus_v (A); the fine pass uses a "
            "fifth of it."
        ),
    )
    astigmatism_lr_angstroms: float = Field(
        default=20.0,
        gt=0.0,
        description=(
            "Adam step on defocus_u - defocus_v (A) in the 2D fits that start from "
            "the search."
        ),
    )
    astigmatism_angle_lr: float = Field(
        default=0.01,
        gt=0.0,
        description=(
            "Adam step on the astigmatism direction (unit-vector components; 0.01 is "
            "about 0.6 degrees) in the 2D fits that start from the search."
        ),
    )
    defocus_model: Literal["grid", "linear"] = "grid"
    use_1d_defocus_for_spatial: bool = False
    spatial_1d_defocus_window_microns: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "With use_1d_defocus_for_spatial, each patch's 1D fit searches defocus "
            "within this half-width (µm) of the whole-image defocus, clipped to "
            "defocus_range_microns, before refining."
        ),
    )
    use_equiphase_for_1d_spatial: bool = True
    equiphase_n_theta: int = 64
    linear_fix_defocus_0_from_1x1: bool = False
    refine_steps_1d: int = 40
    n_iterations_2d: int = 100
    optimize_envelope_1d: bool = True
    b_range_1d: tuple[float, float] = (0.0, 200.0)
    b_step_1d: float = 5.0
    initial_envelope_B: float | None = None
    optimize_phase_shift: bool = False
    phase_shift_model: Literal["grid", "quadratic"] = "grid"
    phase_shift_quadratic_perpendicular_axis: bool = False
    initial_phase_shift: float = 0.0
    mask_laser_axis: bool = False
    laser_axis_mask_width: float = 0.1
    use_amplitude_2d: bool = Field(
        default=False,
        description=(
            "If True, 2D defocus/astigmatism fits sqrt(patch power) against |CTF| "
            "instead of power against CTF². 1D defocus and thickness stay on power."
        ),
    )


class LaserParams(BaseModel):
    """Laser phase plate parameters for optics groups using a laser phase plate.

    Pass this block when you need laser geometry (e.g. axis masking) and/or the
    LPP CTF model. Set ``model_laser=True`` to use the LPP CTF; with
    ``model_laser=False`` a standard CTF is used but ``laser_xy_angle_deg`` and
    ``dual_laser`` still apply when ``mask_laser_axis`` is enabled in
    ``CTFFittingParams``.

    Attributes
    ----------
    model_laser : bool
        If True, use the LPP CTF model for fitting. If False, use the standard
        CTF while still allowing laser-axis masking via ``laser_xy_angle_deg`` and
        ``dual_laser``. Default is False.
    NA : float
        Numerical aperture.
    laser_wavelength_angstrom : float
        Laser wavelength in Angstrom.
    focal_length_angstrom : float
        Focal length in Angstrom.
    laser_xy_angle_deg : float
        Laser angle in the XY plane in degrees, measured from the +ky axis (row
        direction) towards +kx: 0 puts the laser along ky, 90 along kx. Used by
        both the LPP model and the laser-axis mask.
    laser_xz_angle_deg : float
        Laser angle in the XZ plane in degrees.
    laser_long_offset_angstrom : float
        Longitudinal offset in Angstrom.
    laser_trans_offset_angstrom : float
        Transverse offset in Angstrom.
    laser_polarization_angle_deg : float
        Laser polarization angle in degrees.
    peak_phase_deg : float
        Peak phase in degrees.
    dual_laser : bool
        Whether a dual-laser setup is used. Default is True.
    """

    model_laser: bool = False
    NA: float = 0.055
    laser_wavelength_angstrom: float = 10640.0
    focal_length_angstrom: float = 6.8e7
    laser_xy_angle_deg: float = 0.0
    laser_xz_angle_deg: float = 0.0
    laser_long_offset_angstrom: float = 0.0
    laser_trans_offset_angstrom: float = 0.0
    laser_polarization_angle_deg: float = 90.0
    peak_phase_deg: float = 45.0
    dual_laser: bool = True


class ThicknessParams(_EarlyStoppingMixin):
    """Optional thickness estimation and optional refine after the 1D grid.

    Standalone 1D thickness is a grid search. Gradient descent is used only
    if ``refine_dim`` is not ``"none"``. ``"thickness"`` refines thickness
    only (defocus stays at the 2D mean). ``"1d"`` jointly refines defocus
    and thickness. ``"2d"`` jointly refines the defocus field and thickness.
    """

    refine_dim: Literal["none", "thickness", "1d", "2d"] = "2d"
    thickness_range_angstroms: tuple[float, float] = (300.0, 4000.0)
    thickness_step_angstroms: float = 100.0
    thickness_grid_resolution: tuple[int, int, int] | None = Field(
        default=None,
        description=(
            "Thickness spline resolution (nt, nh, nw) for 2D joint refine. "
            "If None, a scalar (1, 1, 1) thickness is used."
        ),
    )
    n_iterations: int = 100
    defocus_lr: float = 0.01
    thickness_lr: float = 50.0
    use_tilt_corrected_ps: bool = Field(
        default=False,
        description=(
            "If True, 1D thickness (grid and joint 1D) uses a CTFFind5-style "
            "tilt-corrected mean power spectrum from the 2D defocus field."
        ),
    )
    use_equiphase: bool = Field(
        default=False,
        description=(
            "If True, 1D thickness (grid and joint 1D) uses equiphase averaging "
            "so astigmatism does not smear Thon rings in the 1D profile."
        ),
    )
    frequency_fit_range_angstroms: tuple[float, float] | None = Field(
        default=None,
        description=(
            "Fit band (low, high) in Å for thickness (1D grid, joint 1D, joint 2D). "
            "If None, fitting_config.frequency_fit_range_angstroms is used."
        ),
    )
    defocus_range_microns: tuple[float, float] | None = Field(
        default=None,
        description=(
            "Defocus clamp (µm) for joint thickness refine. "
            "If None, fitting_config.defocus_range_microns is used."
        ),
    )
