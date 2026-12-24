# torch-tilt-series

[![License](https://img.shields.io/pypi/l/torch-tilt-series.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/primitives/torch-tilt-series/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-tilt-series.svg?color=green)](https://pypi.org/project/torch-tilt-series)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-tilt-series.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Tilt series data structure, projection and subtilt extraction for cryo-ET.

## Overview

This package provides a `TiltSeries` class for working with cryo-ET tilt series alignment geometry in PyTorch, plus loading and preprocessing for the raw tilt images it describes. It supports

* loading alignment metadata from AreTomo (`.aln`) and ETOMO directories using [`alnfile`](https://github.com/teamtomo/alnfile) and [`etomofiles`](https://github.com/teamtomo/etomofiles)
* storing tilt series alignment parameters: one rigid body per tilt (tilt angle, tilt axis angle, x-tilt, translation, scale) and one per-series `stage2tomo` that places the reconstruction relative to the specimen (see the `TiltSeries` docstring for the spaces and gauge freedoms)
* `provenance`: every loader records the loader, the source file, the teamtomo package versions and, from a source checkout, the git commit
* computing projection matrices and projecting 3D points into 2D detector coordinates
* `load_tilt_series_images()`: loading the raw tilt images a `TiltSeries` points to (`image_path`/`image_indices`), via [`mrcfile`](https://github.com/ccpem/mrcfile)
* `normalize_on_central_crop()` / `subtract_plane()`: normalization and linear background subtraction building blocks (`torch_tilt_series.utils`)
* `preprocess_tilt_series_images()`: a full per-image preprocessing pipeline - background plane subtraction, a bandpass filter (mirror-padded and soft-masked to suppress edge artifacts), and central-crop normalization (`torch_tilt_series.preprocessing`)

* per-tilt CTF parameters (`ts.ctf`, a [`torch_ctf.CTF`](../torch-ctf), loaded by `from_warp_xml`), the defocus of 3D points in every tilt (`calculate_defocus_at_points`) and 2D CTFs for the subtilts of 3D points (`calculate_ctf_at_points`, via [`torch-ctf`](../torch-ctf))

All 3D/2D positions are in `zyx`/`yx` coordinates, in Angstroms, relative to the tomogram/detector center. Translations are stored in Angstroms as `(y, x)`.

## CTF

```python
from torch_tilt_series import from_warp_xml, calculate_defocus_at_points, calculate_ctf_at_points

ts = from_warp_xml("TS_01.xml")  # ts.ctf.defocus_um, ts.ctf.astigmatism_um, ... per tilt
defocus = calculate_defocus_at_points(ts, points_zyx)  # (n_points, n_tilts), micrometres
ctf = calculate_ctf_at_points(ts, points_zyx, image_shape=(64, 64), pixel_spacing=6.0)
# (n_points, n_tilts, 64, 33): rfft layout, DC at [0, 0]
```

Defocus and astigmatism are in micrometres (underfocus positive); astigmatism is `(defocus_u - defocus_v) / 2`, its angle in degrees from x towards +y (rows), phase shift in degrees. `ts.ctf.defocus_um[t]` is the defocus at microscope z = 0 (the height of the stage origin: the tomogram centre, unless `stage2tomo` has a translation); a point at height z Angstroms, +z towards the electron source, has defocus `ts.ctf.defocus_um[t] - 1e-4 * z`. The CTF uses torch-ctf's sign: `-amplitude_contrast` at zero frequency, the negative of RELION's. Dose weighting and higher-order aberrations are not included. See [docs/ctf_conventions.md](docs/ctf_conventions.md).

A tilt series can also be built from the CTFs fitted to its exposures, each at its image centre. Passing `exposures` (one `torch_cryo_image_models.Exposure` per tilt, usually without frames) and no `ctf` fills `ts.ctf` from them: an exposure's defocus becomes the defocus at microscope z = 0 by adding `1e-4 * z`, with z the height of the point of the tomogram's central plane at that tilt's image centre (`ts.image_centre_points()`). Those points then have exactly the fitted defocus in `calculate_defocus_at_points`.

Subtilt/subvolume extraction and full volume reconstruction live in [`torch-reconstruct-tomogram`](../../algorithms/torch-reconstruct-tomogram/README.md).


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

## Unreleased

- `TiltSeries.ctf` holds per-tilt CTF parameters as a `torch_ctf.CTF`, which
  `from_warp_xml` loads, and `calculate_defocus_at_points` /
  `calculate_ctf_at_points` give the defocus and 2D CTF of 3D points in every
  tilt.
- `from_warp_xml` absorbs `AreAnglesInverted="True"` into the geometry, with a
  warning: `tilt_angles` are the negatives of Warp's `Angles`, and `stage2tomo`
  holds the negated level angles without a z flip.
  Points project to the same image positions as before, but code that reads
  the tilt angles of such XMLs sees the opposite sign.
- `from_warp_xml` reads the image size from the header of `image_path` when the
  XML has no `ImageDimensionsAngstrom`.
- `TiltSeries` takes the `exposures` of its tilts
  (`torch_cryo_image_models.Exposure`, usually without frames). Without a
  `ctf`, the per-tilt CTF comes from the exposures' CTFs
  (`ctf_from_exposures`): each is fitted at its image centre, so its defocus is
  moved to microscope z = 0 using the height of `image_centre_points`.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
