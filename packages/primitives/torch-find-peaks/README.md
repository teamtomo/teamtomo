# torch-find-peaks

[![License](https://img.shields.io/pypi/l/torch-find-peaks.svg?color=green)](https://github.com/jojoelfe/torch-find-peaks/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-find-peaks.svg?color=green)](https://pypi.org/project/torch-find-peaks)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-find-peaks.svg?color=green)](https://python.org)
[![CI](https://github.com/jojoelfe/torch-find-peaks/actions/workflows/ci.yml/badge.svg)](https://github.com/jojoelfe/torch-find-peaks/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jojoelfe/torch-find-peaks/branch/main/graph/badge.svg)](https://codecov.io/gh/jojoelfe/torch-find-peaks)

Peak finding and fitting using torch

## Changed in 0.7.0

- `refine_peaks_2d()` and `refine_peaks_3d()` return the fitted widths in the
  same order as the coordinates: `[amplitude, y, x, sigma_y, sigma_x]` and
  `[amplitude, z, y, x, sigma_z, sigma_y, sigma_x]` (and the DataFrame columns
  likewise). They used to come back as `sigma_x, sigma_y(, sigma_z)`. Nothing
  raises: index the sigmas by name with `return_as="dataframe"`, or reverse
  the last two (three) columns of the old output.
