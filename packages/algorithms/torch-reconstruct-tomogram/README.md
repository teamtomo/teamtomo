# torch-reconstruct-tomogram

[![License](https://img.shields.io/pypi/l/torch-reconstruct-tomogram.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/algorithms/torch-reconstruct-tomogram/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-reconstruct-tomogram.svg?color=green)](https://pypi.org/project/torch-reconstruct-tomogram)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-reconstruct-tomogram.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

(sub-)Tomogram reconstruction and subtilt extraction for cryo-ET.

## Overview

This package provides (sub-)tomogram reconstruction and subtilt extraction driven entirely from a [`torch-cryo-image-models`](../../primitives/torch-cryo-image-models/README.md) `TiltSeries`. It supports

* `extract_particle_tilt_series()`: extract a subtilt-series at 3D location(s) in the sample
* `reconstruct_subvolume()`: rank-polymorphic reconstruction of 3D patch(es) at location(s) in the sample
* `reconstruct_tomogram()`: full volume reconstruction by tiling reconstructed patches in 3D

`TiltSeries` holds alignment geometry (in Angstroms) plus `image_path`/`image_indices`/`pixel_spacing` metadata. The functions above take a `TiltSeries` and load the matching raw images internally via `torch_cryo_image_models.load_tilt_series_images()`. Pass `images=` to supply already-loaded pixel data instead and skip the disk read; preprocessing (below) still applies to it, so several image stacks reconstructed through one `TiltSeries` are preprocessed identically. That is how even/odd half-tomograms are reconstructed through a single shared alignment without round-tripping the split stacks through disk. `output_pixel_spacing` lets both local (`reconstruct_subvolume`) and global (`reconstruct_tomogram`) reconstruction target an arbitrary output voxel size. Reconstruction happens at the input pixel spacing and is Fourier-rescaled to the requested output size. Reconstruction is performed in Fourier space using central slice insertion. Positions are in `zyx` coordinates, in Angstroms, relative to the tomogram center.

By default (`preprocess=True`) the images are preprocessed with `torch_cryo_image_models.preprocess_tilt_series_images()` before reconstruction: plane subtraction, removal of the mean (no high- or low-pass), and central-crop normalization. These defaults are recommended: they remove background gradients while keeping signal at all frequencies up to Nyquist, and any filter avoids artifacts at the image borders by filtering a mirror-padded copy. Every setting is configurable for maximal flexibility in processing workflows: pass `**preprocessing_kwargs` to override any default (`low=`, `high=`, `falloff=`, `bandpass_padding=`, `subtract_background=`, `normalize=`; see `preprocess_tilt_series_images()`'s docstring), or `preprocess=False` to reconstruct from images you have preprocessed yourself.

After preprocessing (and also with `preprocess=False`), the border of each image is faded to the image mean over `edge_taper=16` output voxels with a cosine, as Warp does. Without it, each tilt's field-of-view edge is backprojected along that tilt's direction and draws lines through the tomogram. The width is in output voxels, so it covers the same part of the tomogram at any `output_pixel_spacing`; `edge_taper=0` turns it off.

Each tilt is multiplied by the cosine of its tilt angle (`cos_tilt_weighting=True`), which down-weights the noisier high tilts, and each frequency is divided by the number of tilts that sample it, but by no less than `weight_floor=2.0`, which keeps sparsely sampled high frequencies from being amplified into noise. `cos_tilt_weighting=False, weight_floor=1.0` weights all tilts equally and only stops frequencies sampled by less than one tilt from being amplified; use it for networks trained on such reconstructions, such as MissAlignment's.

![Old and new default weighting on two EMPIAR-10499 tilt series: slices, easymode sample segmentation and radial power spectra](docs/assets/weighting_before_after.jpg)

*EMPIAR-10499 with `cos_tilt_weighting=False, weight_floor=1.0` ("old defaults") and with the defaults ("new defaults"). The noise no longer hides the sample from easymode's segmentation network (orange).*

## Memory

`reconstruct_subvolume` and `reconstruct_tomogram` reconstruct patches in chunks
whose working memory fits `max_memory_gb` (default 2). The result does not depend
on it; the images and the output come on top. `benchmarks/bench.py` times both
functions, and their peak memory, against the same pipeline written plainly
(`tests/_spec.py`), which the tests also check them against.

## CTF weighting

Pass `ctf_weighting=True` to `reconstruct_subvolume()` or `reconstruct_tomogram()` to weight the reconstruction by the CTF of the tilts, as Warp does. The CTF parameters come from `tilt_series.ctf`, a `torch_ctf.CTF` with a scalar or one value per tilt for each field (`from_warp_xml` loads it). Each patch is reconstructed from its crops multiplied by their CTF at the patch center (`torch_cryo_image_models.calculate_ctf_at_points`, so at the defocus of the patch's height in each tilt), inserted with `|CTF|` as weights and divided by the summed `|CTF|`. Every frequency is then the `|CTF|`-weighted average of the phase-flipped tilts. The contrast is inverted relative to the images (dark particles come back bright), which marks a CTF-weighted reconstruction, and the CTF amplitude is not deconvolved (see `torch_fourier_filter.wiener.ctf_deconvolve()` for that). `cos_tilt_weighting` and `weight_floor` apply as they do without CTF weighting.

```python
from torch_cryo_image_models import from_warp_xml
from torch_reconstruct_tomogram import reconstruct_tomogram

tilt_series = from_warp_xml("TS_01.xml")
tomogram = reconstruct_tomogram(
    tilt_series, (300, 1000, 1000), sidelength=64, ctf_weighting=True
)
```

The CTF spreads the signal of a point over about `wavelength * defocus / resolution` (~100 Angstroms at 2 um defocus and 4 Angstroms), and only what falls inside a patch's crops is recovered: patches (`sidelength + 2 * blend_margin` voxels) should be at least that large. A larger `blend_margin` grows the patches without changing their spacing.

## Installation

```bash
pip install torch-reconstruct-tomogram
```

To load a tilt series from AreTomo or ETOMO output, also install the IO dependencies for [`torch-cryo-image-models`](../../primitives/torch-cryo-image-models/README.md):

```bash
pip install torch-cryo-image-models[io]
```

## Examples

See the [`examples/`](examples/) folder for scripts showing how to load a tilt series, reconstruct subvolumes and tomograms, and save the result.

## Changed in 0.9.0

- **Breaking:** `reconstruct_subvolume` and `reconstruct_tomogram` weight each
  tilt by cos(tilt angle) and divide by insertion weights of at least 2 instead
  of 1, so the values and power spectrum of every reconstruction change. Pass
  `cos_tilt_weighting=False, weight_floor=1.0` for the previous result.
- **Breaking:** `reconstruct_tomogram`'s `batch_size` is replaced by `max_memory_gb`, also on
  `reconstruct_subvolume`, which no longer reconstructs every subvolume at once.
  `output_pixel_spacing` is now `reconstruct_tomogram`'s fourth positional
  argument.
- Faster (about 1.5x on the CPU and 1.8x on Apple GPUs) with the
  same results to float32 rounding, and differentiable with respect to `images`
  with torch-fourier-slice's Mojo backend.
- `reconstruct_subvolume` and `reconstruct_tomogram` take a keyword-only
  `ctf_weighting` option (default `False`) for Warp-style CTF weighting with
  the CTF parameters in `tilt_series.ctf`, see [CTF weighting](#ctf-weighting).
- Requires `torch-ctf>=0.8.0`.

## Changed in 0.8.0

- Requires `torch-fourier-slice>=0.8.0`.
- The gridding correction is the separable trilinear one,
  `sinc²(kz)·sinc²(ky)·sinc²(kx)`, which matches the insertion's interpolation,
  instead of `sinc²(|k|)`. Results change by up to 3%, towards the corners of
  each subvolume, and are the same along the axes.
- `reconstruct_subvolume` and `reconstruct_tomogram` take a keyword-only
  `gridding_correction` option (default `True`). Turn it off for networks
  trained on uncorrected subvolumes, such as MissAlignment's.

## Changed in 0.7.0

- Requires `torch-fourier-slice>=0.7.0`.
- `reconstruct_subvolume` returns `(s, s, s)` for odd `sidelength` (it returned
  `s + 1`), and `reconstruct_tomogram` no longer places odd-sized patches one voxel
  off.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
