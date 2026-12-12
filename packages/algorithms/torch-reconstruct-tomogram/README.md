# torch-reconstruct-tomogram

[![License](https://img.shields.io/pypi/l/torch-reconstruct-tomogram.svg?color=green)](https://github.com/teamtomo/torch-reconstruct-tomogram/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-reconstruct-tomogram.svg?color=green)](https://pypi.org/project/torch-reconstruct-tomogram)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-reconstruct-tomogram.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/torch-reconstruct-tomogram/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/torch-reconstruct-tomogram/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/torch-reconstruct-tomogram/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/torch-reconstruct-tomogram)

(sub-)Tomogram reconstruction and subtilt extraction for cryo-ET.

## Overview

This package provides (sub-)tomogram reconstruction and subtilt extraction driven entirely from a [`torch-tilt-series`](https://github.com/teamtomo/torch-tilt-series) `TiltSeries`. It supports

* `extract_particle_tilt_series()`: extract a subtilt-series at 3D location(s) in the sample
* `reconstruct_subvolume()`: rank-polymorphic reconstruction of 3D patch(es) at location(s) in the sample
* `reconstruct_tomogram()`: full volume reconstruction by tiling reconstructed patches in 3D

`TiltSeries` holds alignment geometry (in Angstroms) plus `image_path`/`image_indices`/`pixel_spacing` metadata. The functions above take a `TiltSeries` and load the matching raw images internally via `torch_tilt_series.load_tilt_series_images()`. Pass `images=` to supply already-loaded pixel data instead and skip the disk read; preprocessing (below) still applies to it, so several image stacks reconstructed through one `TiltSeries` are preprocessed identically. That is how even/odd half-tomograms are reconstructed through a single shared alignment without round-tripping the split stacks through disk. `output_pixel_spacing` lets both local (`reconstruct_subvolume`) and global (`reconstruct_tomogram`) reconstruction target an arbitrary output voxel size. Reconstruction happens at the input pixel spacing and is Fourier-rescaled to the requested output size. Reconstruction is performed in Fourier space using central slice insertion. Positions are in `zyx` coordinates, in Angstroms, relative to the tomogram center.

By default (`preprocess=True`) the images are preprocessed with `torch_tilt_series.preprocess_tilt_series_images()` before reconstruction: plane subtraction, a hard high-pass at one period per reconstructed box (the patch spacing for `reconstruct_tomogram`, the subvolume size for `reconstruct_subvolume`) with no low-pass, and central-crop normalization. These defaults are recommended: they remove edge artifacts - the low-frequency field that structure larger than a box leaves, which shows most at the edges of the tomogram, and filtering artifacts at the image borders, which the bandpass avoids by filtering a mirror-padded copy - while keeping signal up to Nyquist. Every setting is configurable for maximal flexibility in processing workflows: pass `**preprocessing_kwargs` to override any default (`low=`, `high=`, `falloff=`, `bandpass_padding=`, `subtract_background=`, `normalize=`; see `preprocess_tilt_series_images()`'s docstring), or `preprocess=False` to reconstruct from images you have preprocessed yourself.

## Installation

```bash
pip install torch-reconstruct-tomogram
```

To load a tilt series from AreTomo or ETOMO output, also install the IO dependencies for [`torch-tilt-series`](https://github.com/teamtomo/torch-tilt-series):

```bash
pip install torch-tilt-series[io]
```

## Examples

See the [`examples/`](examples/) folder for scripts showing how to load a tilt series, reconstruct subvolumes and tomograms, and save the result.

## Changed in 0.7.0

- Requires `torch-fourier-slice>=0.7.0`.
- `reconstruct_subvolume` returns `(s, s, s)` for odd `sidelength` (it returned
  `s + 1`), and `reconstruct_tomogram` no longer places odd-sized patches one voxel
  off.
- With `preprocess=True` (the default), the images are high-passed at one period
  per reconstructed box: `low` defaults to
  `input_pixel_spacing / (sidelength * output_pixel_spacing)` cycles per input
  pixel, a hard cutoff, where `sidelength` is the patch spacing of
  `reconstruct_tomogram` or the box size of `reconstruct_subvolume`. Patches are
  reconstructed independently, so structure larger than a patch came out as a
  low-frequency field, strongest at the edges of the tomogram. Subvolumes lose
  structure larger than their box, which they could only hold as an offset or
  gradient. Pass `low=0` for the previous behaviour (only the mean removed), or
  `low=` to choose another cutoff.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
