# torch-segment-fiducials-2d

[![License](https://img.shields.io/pypi/l/torch-segment-fiducials-2d.svg?color=green)](https://github.com/teamtomo/torch-segment-fiducials-2d/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-segment-fiducials-2d.svg?color=green)](https://pypi.org/project/torch-segment-fiducials-2d)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-segment-fiducials-2d.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/torch-segment-fiducials-2d/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/torch-segment-fiducials-2d/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/torch-segment-fiducials-2d/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/torch-segment-fiducials-2d)

> **Deprecated.** Use [torch-segment-micrograph](../torch-segment-micrograph), which now contains the fiducial segmentation network.

This package is a thin wrapper that keeps existing code working and emits a `DeprecationWarning`. To migrate:

| Before (`torch_segment_fiducials_2d`) | After (`torch_segment_micrograph`) |
|---|---|
| `predict_fiducial_probabilities(image, pixel_spacing)` | `predict_probabilities(image, pixel_spacing, "fiducial")` |
| `predict_fiducial_mask(image, pixel_spacing, probability_threshold)` | `predict_mask(image, pixel_spacing, "fiducial", threshold=probability_threshold)` |

The new functions return results on the device of `image`; these wrappers return them on the CPU.

## Training

Training is not part of the installed package. The training code (Lightning module, dataset, data download) lives in [`training/`](training) and needs the `train` dependency group. See [training/README.md](training/README.md).
