# torch-refine-tilt-axis-angle

[![License](https://img.shields.io/pypi/l/torch-refine-tilt-axis-angle.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/algorithms/torch-refine-tilt-axis-angle/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-refine-tilt-axis-angle.svg?color=green)](https://pypi.org/project/torch-refine-tilt-axis-angle)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-refine-tilt-axis-angle.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Tilt-axis angle optimization for tilt series using common lines.

## Overview

torch-refine-tilt-axis-angle finds the tilt-axis angle of a translationally
aligned tilt series from its common line: the line through the origin of
Fourier space that all tilt images share, oriented perpendicular to the tilt
axis. The coherence of the images' Fourier transforms (the power of their
coherent sum, normalized by the sum of their individual powers) is computed
across the stack, and a two-stage angular grid search (coarse, then a finer
search around the coarse optimum) locates the orientation of highest total
coherence, sampled with bilinear interpolation. The whole search is evaluated
as batched tensor operations, so every candidate angle is scored in parallel
rather than in a Python loop.

Rectangular images are handled natively, without cropping to square, so no
image data is discarded.

## Installation

```bash
pip install torch-refine-tilt-axis-angle
```

## Usage

```python
import torch
from torch_refine_tilt_axis_angle import refine_tilt_axis_angle

# Load or create your tilt series
# tilt_series shape: (batch, height, width) - batch is number of tilt images
# Example: tilt_series with shape (61, 512, 512) - 61 tilt images of 512x512 pixels
tilt_series = torch.randn(61, 512, 512)

# Specify an initial guess for the tilt axis angle (the default is 90.0,
# which searches the full [0, 180] range). This can be the value from an
# MDOC file.
initial_tilt_axis_angle = 50.0

# Run tilt axis angle refinement.
new_tilt_axis_angle = refine_tilt_axis_angle(
    tilt_series=tilt_series,
    tilt_axis_angle=initial_tilt_axis_angle,
)
```

Common lines give the axis only up to 180 degrees. `resolve_tilt_axis_direction`
chooses between `a` and `a - 180` by comparing the defocus gradient measured in
the high tilts with the one the geometry predicts:

```python
from torch_ctf_estimation import estimate_ctf
from torch_refine_tilt_axis_angle import resolve_tilt_axis_direction

gradients = torch.full((n_tilts, 2), torch.nan)
for i in high_tilts:  # full-resolution images, in the tilt series' orientation
    _, _, fit = estimate_ctf(images[i], optical, linear_fitting)  # defocus_model="linear"
    gradients[i] = torch.tensor(fit.linear_defocus_gradient_yx(pixel_spacing, images[i].shape))
tilt_axis_angle, agreement = resolve_tilt_axis_direction(tilt_series, gradients)
```

## License

This package is distributed under the BSD 3-Clause License.
