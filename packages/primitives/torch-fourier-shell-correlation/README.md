# torch-fourier-shell-correlation

[![License](https://img.shields.io/pypi/l/torch-fourier-shell-correlation.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/primitives/torch-fourier-shell-correlation/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-fourier-shell-correlation.svg?color=green)](https://pypi.org/project/torch-fourier-shell-correlation)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-fourier-shell-correlation.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Compute the Fourier shell correlation (FSC) and Fourier ring correlation (FRC)
in PyTorch.

The FSC between two independent half-maps measures how well they agree as a
function of spatial frequency, and is the standard resolution measure in
cryo-EM.

## Installation

```bash
pip install torch-fourier-shell-correlation
```

## Usage

```python
import torch
from torch_fourier_shell_correlation import (
    fourier_shell_correlation,
    fsc_auc,
    fsc_frequencies,
    fsc_from_sums,
    fsc_resolution,
    fsc_sums,
)

half1, half2 = torch.rand(2, 64, 64, 64).unbind(0)
curve = fourier_shell_correlation(half1, half2)  # (33,), shell k at k / 64 cycles/px

frequencies = fsc_frequencies(64, pixel_spacing=1.5)  # (33,) cycles per Å
resolution = fsc_resolution(curve, pixel_spacing=1.5, threshold=0.143)  # Å
auc = fsc_auc(curve)  # mean of max(FSC, 0) over non-DC shells, in [0, 1]

# accumulate FSC over many batches, weighting each pair by its power per shell
sums = None
for a, b in [(half1[None], half2[None])] * 3:
    batch_sums = fsc_sums(a, b)  # pooled over the batch dimension
    sums = batch_sums if sums is None else sums + batch_sums
pooled_curve = fsc_from_sums(sums)
```

`fsc_resolution` returns the first crossing below the threshold after the DC shell,
linearly interpolated in frequency between shells. A curve that never crosses returns
the resolution of the last shell (Nyquist, `2 * pixel_spacing`, for even box sizes).

`directional_fsc(a, b, weight)` restricts the FSC to Fourier components selected by a
per-component weight or mask in rfft layout, e.g. measured vs missing-wedge directions.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
