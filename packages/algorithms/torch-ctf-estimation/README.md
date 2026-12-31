# torch-ctf-estimation

[![License](https://img.shields.io/pypi/l/torch-ctf-estimation.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/algorithms/torch-ctf-estimation/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-ctf-estimation.svg?color=green)](https://pypi.org/project/torch-ctf-estimation)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-ctf-estimation.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Contrast transfer function estimation for cryo-EM images in PyTorch.

## Overview

`torch-ctf-estimation` fits defocus, astigmatism, and (optionally) sample
thickness from a micrograph power spectrum.

- 1D defocus on the mean spectrum, then 2D defocus / astigmatism on patches
- Spatial defocus as a spline grid or a linear tilt model
- 1D thickness grid search against a thickness-modulated CTF, with optional
  joint defocus+thickness refinement (1D scalar or 2D field)
- Laser phase plate (LPP) CTF support via `torch-ctf`

This package is the algorithm: `estimate_ctf` (defocus only) and
`estimate_ctf_and_thickness` (defocus + thickness) are self-contained
compositions of the lower-level primitives, usable directly from notebooks,
tests, or another program. Downstream tools can chain these primitives
differently and add optics / metrics file I/O.

## Installation

This package is part of the [TeamTomo monorepo](https://github.com/teamtomo/teamtomo).
See the main repository README for development setup instructions.

## Usage

```python
import torch
from torch_ctf_estimation import estimate_ctf
from torch_ctf_estimation.models import CTFFittingParams, OpticalParams

image = torch.randn(1024, 1024)
optical = OpticalParams(
    pixel_spacing_angstroms=1.0,
    voltage_kev=300.0,
    spherical_aberration_mm=2.7,
    amplitude_contrast_fraction=0.07,
)
fitting = CTFFittingParams(
    defocus_grid_resolution=(1, 3, 3),
    frequency_fit_range_angstroms=(30.0, 5.0),
    defocus_range_microns=(0.5, 5.0),
    patch_sidelength_angstroms=790.0,
)
mean_ps, result1d, result2d = estimate_ctf(image, optical, fitting)
```

Images are downsampled for fitting so that Nyquist sits at the high-resolution
limit of the fit range (2.5 Å per pixel in the example above), and never upsampled.
You get a warning if the image itself does not reach that limit. Patches are given
in Å, so they cover the same area whatever the fit range, and
`result1d.pixel_spacing_angstroms` is the pixel spacing of `mean_ps`. A finer
limit means more pixels per patch: a fit to 3 Å takes about three times as long as
one to 6 Å.

At high defocus the Thon rings get close together. Two samples per ring at the fit
limit `d` need a patch of about `4 λ Δf / d` Å, with `λ` the electron wavelength
(0.0197 Å at 300 kV) and `Δf` the defocus. The default 768 Å patch holds up to
about 4.9 µm of defocus for a fit to 5 Å and 2.9 µm for a fit to 3 Å; at 8 µm and
5 Å use about 1300 Å.

To also estimate sample thickness, use `estimate_ctf_and_thickness` with a
`ThicknessParams`:

```python
from torch_ctf_estimation import estimate_ctf_and_thickness
from torch_ctf_estimation.models import ThicknessParams

thickness = ThicknessParams(refine_dim="2d")
result = estimate_ctf_and_thickness(image, optical, fitting, thickness)
result.result2d, result.thickness1d, result.thickness_joint
```

## Changed in 0.8.0

- `OpticalParams.target_pixel_spacing_angstroms` is removed. Images are
  downsampled so that Nyquist sits at the high-resolution limit of the fit range
  (the defocus or thickness range, whichever is finer), and never upsampled. Fits
  to 5 Å used to stop at 6 Å.
- `CTFFittingParams.patch_sidelength` (pixels) is now `patch_sidelength_angstroms`
  (default 768 Å, the old 256 px at 3 Å), and `laser_axis_mask_width` (cycles per
  pixel) is now `laser_axis_mask_width_inverse_angstroms` (default 1/30 Å⁻¹, the old
  0.1 at 3 Å). The 2D background blur has a fixed width in 1/Å as well.
- `prepare_image_for_ctf` requires `target_pixel_spacing_angstroms`;
  `fitting_pixel_spacing` gives the spacing `estimate_ctf` uses.
- Unknown or removed fields of `OpticalParams`, `CTFFittingParams`, `LaserParams`
  and `ThicknessParams` raise a `ValidationError` instead of being ignored.
- `Defocus1DResults.pixel_spacing_angstroms` records the pixel spacing of the
  fitted spectrum.
- The tilt-corrected thickness spectrum leaves out reads past Nyquist.
- `CTF` (`ctf_model` of the 1D results) is now `torch_ctf.CTF`, a dataclass,
  instead of a pydantic model. It is still importable from
  `torch_ctf_estimation.models`. It adds `astigmatism_um` and
  `astigmatism_angle_degrees`, both 0 in the 1D results, which serialize as two
  extra keys.

## Changed in 0.7.0

- Requires `torch-ctf>=0.7.0` and `torch-grid-utils>=0.7.0`.
- `extract_ctf_patches` returns the patch shape as an `(h, w)` tuple instead of a
  sidelength.
- The 2D estimators, `apply_laser_axis_mask`, `warp_rfft_power_isotropic` and the
  tilt-corrected power spectra take an optional `image_shape`. Without it the
  patches are assumed square, and a spectrum whose width is not `h // 2 + 1`
  raises `ValueError`. Pass `image_shape` for non-square patches.
- Odd patch sizes no longer give false astigmatism (2D) or a defocus bias (1D),
  and non-square whole images are fitted with their true shape.
- The returned pixel spacing is the one the rescale achieved, which can differ
  slightly from the target (e.g. 3.00073 Å instead of 3 Å).
- The single-laser axis mask measures `laser_xy_angle_deg` from +ky, like the LPP
  model, so it masks the strip the laser actually covers. Dual-laser masks (the
  default) are unchanged.
- The equiphase 1D profile is referenced to the mean defocus, so astigmatism no
  longer shifts the fitted 1D defocus.
- With `LaserParams(model_laser=True)` the LPP CTF uses torch-ctf's corrected
  plate phase, `eta(0) - eta(k)` instead of `eta(k)`, in the 2D, thickness and
  equiphase 1D fits, so laser-modelled results change.
