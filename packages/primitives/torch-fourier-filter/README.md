# torch-fourier-filter

[![License](https://img.shields.io/pypi/l/torch-fourier-filter.svg?color=green)](https://github.com/jdickerson95/torch-fourier-filter/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-fourier-filter.svg?color=green)](https://pypi.org/project/torch-fourier-filter)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-fourier-filter.svg?color=green)](https://python.org)
[![CI](https://github.com/jdickerson95/torch-fourier-filter/actions/workflows/ci.yml/badge.svg)](https://github.com/jdickerson95/torch-fourier-filter/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jdickerson95/torch-fourier-filter/branch/main/graph/badge.svg)](https://codecov.io/gh/jdickerson95/torch-fourier-filter)

Fourier space filters for image and volumes in pyTorch

Install via source using
```zsh
pip install -e .
```
And for development and testing use
```zsh
pip install -e ".[dev,test]"
```

Make sure to run tests before any commits:
```zsh
python -m pytest
```

## Per-frame B-factor dose weighting

The dose weighting functions take RELION's per-frame model as an alternative to
Grant & Grigorieff's: give `frame_bfactors` and `frame_log_scales` (one per frame)
and each frame is weighted with w_f(k) = exp(B_f k²/4 + C_f) instead. Both models
are normalised the same way at each frequency and share one code path, so this
works with `dose_weight_movie` (whole or `memory_efficient=True`) and with the
streaming pair `dose_weight_normalization_grid` / `dose_weight_frame_chunk`. Where
the B-factors and log scales come from (a default curve, or a fit to your
particles) is up to the caller.

`envelopes.matched_envelope` gives the signal envelope of a sum weighted this way,
for a matched template.

```python
from torch_fourier_filter.dose_weight import dose_weight_movie
from torch_fourier_filter.envelopes import matched_envelope

weighted = dose_weight_movie(
    movie_dft, (h, w), pixel_size, frame_bfactors=B, frame_log_scales=C
)
image_dft = weighted.sum(0)
envelope = matched_envelope(frequency, B, C)  # frequency in 1/Å, any shape
```

## Changed in 0.7.0

- `power_spectral_density` and `whitening_filter` take `image_shape`, which is
  required for rfft input (the default) and raises `ValueError` when missing:
  real widths `2k` and `2k + 1` give the same rfft width. Odd widths now work.
- `whitening.real_space_shape_from_dft_shape` and `dft_utils.rfft_shape` are
  removed. Use `torch_grid_utils.image_shape_from_dft_shape` and
  `torch_grid_utils.rfft_shape`.
- `phase_randomize` keeps the spectrum Hermitian, so it preserves magnitudes and
  returns real images for any size. Random outputs differ from earlier versions.
- `rotational_average_dft_2d` and `rotational_average_dft_3d` bin centers are at
  `k / n`, which changes the frequencies for odd sizes only.
