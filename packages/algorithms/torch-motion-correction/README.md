# torch-motion-correction

[![License](https://img.shields.io/pypi/l/torch-motion-correction.svg?color=green)](https://github.com/teamtomo/torch-motion-correction/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-motion-correction.svg?color=green)](https://pypi.org/project/torch-motion-correction)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-motion-correction.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/torch-motion-correction/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/torch-motion-correction/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/torch-motion-correction/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/torch-motion-correction)

Movie motion estimation and correction using PyTorch. Implements a spline-based deformation field to model the beam-induced motion over movie collection.

## Implemented algorithms

- Cross-correlation-based global motion estimation (see `estimate_global_motion` in [estimate_motion_xc.py](src/torch_motion_correction/estimate_motion_xc.py))
- Spline-based local motion estimation (see `estimate_local_motion` in [estimate_motion_optimizer.py](src/torch_motion_correction/estimate_motion_optimizer.py))
- Motion correction of movie (not summation to final micrograph) using estimated deformation field (see `correct_motion` in [correct_motion.py](src/torch_motion_correction/correct_motion.py)). The field is evaluated exactly at every pixel, with torch-image-interpolation's `apply_deformation_field`. Up to 0.6 it was upsampled from a grid of 10 x 10 points per control point, which was off by up to a few tenths of a pixel where the field bends sharply. The same goes for `correct_motion_two_grids`.

## Changed in 0.7.0

- Cross-correlation peaks are always refined to sub-pixel precision, in
  `estimate_global_motion` (which returned whole-pixel shifts) and in
  `estimate_motion_cross_correlation_patches`, also for shifts within a pixel
  of zero (which were not refined). `XCRefinementConfig.sub_pixel_refinement`
  is removed: passing it raises a `TypeError`.
- `estimate_global_motion` matches each frame against the aligned sum of the other
  frames, in `num_iterations=3` iterations, instead of against the middle frame
  alone, which was noisy at low dose. `reference_frame` now sets the reference of
  the first iteration only, which helps if the drift is tens of pixels; add
  `num_iterations=1` to match against it alone.
- With `optimizer_type="lbfgs"`, `estimate_local_motion` runs L-BFGS as one
  optimizer call that stops on its own tolerances (it previously stalled with
  one loss evaluation per step):
  - `max_iterations` caps the iterations of that single L-BFGS call;
  - the trajectory records every loss evaluation, line-search trials included;
  - the default tolerances change to `tolerance_change=1e-6` and
    `tolerance_grad=1e-7`, in units of the first step (the loss is scaled so
    that step is `lr` = 1 Å);
  - `early_stopping` is ignored, with a warning.
- `estimate_global_motion` and `estimate_motion_cross_correlation_patches`
  cross-correlate at `working_pixel_spacing`, by default
  `frequency_range[1] / 4`: each image's rfft is cropped to it after masking,
  as `estimate_local_motion` already did at `frequency_range[1] / 2`.
  `downsample_factor` (average pooling) is deprecated, with a `FutureWarning`:
  it now sets `working_pixel_spacing` to `downsample_factor * pixel_spacing`,
  and passing both raises a `ValueError`.

## Authors

- Alister Burt (started when working at MRC-LMB, continued at Genentech)
- Josh Dickerson (UC Berkeley)
- Matthew Giammar (UC Berkeley)

