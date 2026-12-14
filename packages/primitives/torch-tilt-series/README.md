# torch-tilt-series

[![License](https://img.shields.io/pypi/l/torch-tilt-series.svg?color=green)](https://github.com/teamtomo/torch-tilt-series/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-tilt-series.svg?color=green)](https://pypi.org/project/torch-tilt-series)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-tilt-series.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/torch-tilt-series/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/torch-tilt-series/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/torch-tilt-series/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/torch-tilt-series)

Tilt series data structure, projection and subtilt extraction for cryo-ET.

## Overview

This package provides a `TiltSeries` class for working with cryo-ET tilt series alignment geometry in PyTorch, plus loading and preprocessing for the raw tilt images it describes. It supports

* loading alignment metadata from AreTomo (`.aln`) and ETOMO directories using [`alnfile`](https://github.com/teamtomo/alnfile) and [`etomofiles`](https://github.com/teamtomo/etomofiles)
* storing tilt series alignment parameters (tilt angles, tilt axis angles, translations, x-tilts) and coordinate-space transforms (see the `TiltSeries` docstring)
* computing projection matrices and projecting 3D points into 2D detector coordinates
* `load_tilt_series_images()`: loading the raw tilt images a `TiltSeries` points to (`image_path`/`image_indices`), via [`mrcfile`](https://github.com/ccpem/mrcfile)
* `normalize_on_central_crop()` / `subtract_plane()`: normalization and linear background subtraction building blocks (`torch_tilt_series.utils`)
* `preprocess_tilt_series_images()`: a full per-image preprocessing pipeline - background plane subtraction, a bandpass filter (mirror-padded and soft-masked to suppress edge artifacts), and central-crop normalization (`torch_tilt_series.preprocessing`)

* per-tilt CTF parameters (fields on `TiltSeries`, loaded by `from_warp_xml`), the defocus of 3D points in every tilt (`calculate_defocus_at_points`) and 2D CTFs for the subtilts of 3D points (`calculate_ctf_at_points`, via [`torch-ctf`](../torch-ctf))

All 3D/2D positions are in `zyx`/`yx` coordinates, in Angstroms, relative to the tomogram/detector center. Translations are stored in Angstroms as `(y, x)`.

## CTF

```python
from torch_tilt_series import from_warp_xml, calculate_defocus_at_points, calculate_ctf_at_points

ts = from_warp_xml("TS_01.xml")  # ts.defocus, ts.astigmatism, ts.phase_shift, ... per tilt
defocus = calculate_defocus_at_points(ts, points_zyx)  # (n_points, n_tilts), micrometres
ctf = calculate_ctf_at_points(ts, points_zyx, image_shape=(64, 64), pixel_spacing=6.0)
# (n_points, n_tilts, 64, 33): rfft layout, DC at [0, 0]
```

Defocus and astigmatism are in micrometres (underfocus positive); astigmatism is `(defocus_u - defocus_v) / 2`, its angle in degrees from x towards +y (rows), phase shift in degrees. `ts.defocus[t]` is the defocus at microscope z = 0 (the plane through the tilt axis and the tomogram centre); a point at height z Angstroms, +z towards the electron source, has defocus `ts.defocus[t] - 1e-4 * z`. The CTF uses torch-ctf's sign: `-amplitude_contrast` at zero frequency, the negative of RELION's. Dose weighting and higher-order aberrations are not included. See [docs/ctf_conventions.md](docs/ctf_conventions.md).

Subtilt/subvolume extraction and full volume reconstruction live in [`torch-reconstruct-tomogram`](https://github.com/teamtomo/torch-reconstruct-tomogram).


## Installation

```bash
pip install torch-tilt-series
```

To load alignment data from AreTomo or ETOMO files, or raw tilt images via `load_tilt_series_images()`, install the optional IO dependencies:

```bash
pip install torch-tilt-series[io]
```

## Examples

See the [`examples/`](examples/) folder for scripts showing how to load a tilt series and use the API.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
