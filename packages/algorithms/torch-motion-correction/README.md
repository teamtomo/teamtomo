# torch-motion-correction

[![License](https://img.shields.io/pypi/l/torch-motion-correction.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/algorithms/torch-motion-correction/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-motion-correction.svg?color=green)](https://pypi.org/project/torch-motion-correction)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-motion-correction.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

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

## Installation

```bash
pip install torch-motion-correction
```

## Usage

Motion is estimated as a `DeformationField` (shifts in Å over time and space),
first for whole frames by cross-correlation, then refined to local motion with a
spline model, and finally applied to every frame. The example below runs on a
synthetic movie drifting half a pixel per frame:

```python
import torch
from torch_fourier_shift import fourier_shift_image_2d
from torch_motion_correction import (
    PatchSamplingConfig,
    correct_motion,
    estimate_global_motion,
    estimate_local_motion,
)

# A synthetic 10-frame movie (t, h, w) drifting 0.5 px per frame in y and x
frame = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 512, 512), 5, 1, 2)[0, 0]
drift = torch.linspace(0, 4.5, 10)[:, None].expand(10, 2)  # (t, 2) yx shifts, px
movie = fourier_shift_image_2d(frame, shifts=drift)
movie = movie + 0.1 * torch.randn_like(movie)
pixel_spacing = 1.0  # Å

# 1. Whole-frame (global) motion by cross-correlation
global_field = estimate_global_motion(movie, pixel_spacing=pixel_spacing)

# 2. Refine to local motion, starting from the global estimate
local_field, tracker = estimate_local_motion(
    movie,
    pixel_spacing=pixel_spacing,
    deformation_field_resolution=(10, 4, 4),  # (t, gh, gw) spline control points
    patch_sampling=PatchSamplingConfig(patch_shape=(128, 128)),
    initial_deformation_field=global_field,
)

# 3. Correct every frame, then sum to a micrograph
corrected = correct_motion(movie, local_field, pixel_spacing=pixel_spacing)
micrograph = corrected.mean(dim=0)
```

Pass `device=torch.device("cuda")` to the estimation and correction functions to
run on a GPU; the movie itself can stay on the CPU.

## Authors

- Alister Burt (started when working at MRC-LMB, continued at Genentech)
- Josh Dickerson (UC Berkeley)
- Matthew Giammar (UC Berkeley)

