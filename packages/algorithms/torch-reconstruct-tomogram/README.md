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

By default (`preprocess=True`) the images are preprocessed with `torch_tilt_series.preprocess_tilt_series_images()` before reconstruction: plane subtraction, removal of the mean (no high- or low-pass), and central-crop normalization. These defaults are recommended: they remove background gradients while keeping signal at all frequencies up to Nyquist, and any filter avoids artifacts at the image borders by filtering a mirror-padded copy. Every setting is configurable for maximal flexibility in processing workflows: pass `**preprocessing_kwargs` to override any default (`low=`, `high=`, `falloff=`, `bandpass_padding=`, `subtract_background=`, `normalize=`; see `preprocess_tilt_series_images()`'s docstring), or `preprocess=False` to reconstruct from images you have preprocessed yourself.

After preprocessing (and also with `preprocess=False`), the border of each image is faded to the image mean over `edge_taper=16` output voxels with a cosine, as Warp does. Without it, each tilt's field-of-view edge is backprojected along that tilt's direction and draws lines through the tomogram. The width is in output voxels, so it covers the same part of the tomogram at any `output_pixel_spacing`; `edge_taper=0` turns it off.

## Memory

`reconstruct_subvolume` and `reconstruct_tomogram` reconstruct patches in chunks
whose working memory fits `max_memory_gb` (default 2). The result does not depend
on it; the images and the output come on top. `benchmarks/bench.py` times both
functions, and their peak memory, against the same pipeline written plainly
(`tests/_reference.py`), which the tests also check them against.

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
- `reconstruct_tomogram`'s `batch_size` is replaced by `max_memory_gb`, also on
  `reconstruct_subvolume`, which no longer reconstructs every subvolume at once.
  `output_pixel_spacing` is now `reconstruct_tomogram`'s fourth positional
  argument.
- Faster (about 1.5x on the CPU and 1.8x on Apple GPUs) with the
  same results to float32 rounding, and differentiable with respect to `images`
  with torch-fourier-slice's Mojo backend.
- `reconstruct_subvolume` returns `(s, s, s)` for odd `sidelength` (it returned
  `s + 1`), and `reconstruct_tomogram` no longer places odd-sized patches one voxel
  off.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
