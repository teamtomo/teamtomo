# torch-segment-tomogram-boundaries

Find the sample slab (lamella or cell) in a cryo-ET tomogram. You get either
a per-voxel slab mask from a pretrained 2D U-Net or, with no network, the
z-range that holds the visible sample.

```python
import torch
from torch_segment_tomogram_boundaries import (
    find_sample_z_range,
    fit_slab_planes,
    mask_from_planes,
    predict_slab_mask,
)

tomogram = torch.randn(200, 512, 512)  # (d, h, w)

# U-Net mask, cleaned up with a plane fit to its top and bottom surfaces
mask = predict_slab_mask(tomogram)
planes = fit_slab_planes(mask)
slab = mask_from_planes(planes, tuple(tomogram.shape))

# no network: tomogram[start:stop] holds the visible sample
start, stop = find_sample_z_range(tomogram, pixel_spacing=40.0)
```

## U-Net

`predict_slab_probabilities` and `predict_slab_mask` run the network of the
original package (formerly `torch-tomo-slab`, by Pranav N. M. Shah) on every
XZ and every YZ section and average the two directions. The released weights
are downloaded from Zenodo
([10.5281/zenodo.17344782](https://doi.org/10.5281/zenodo.17344782)) on first
use, checked against their sha256 and loaded with `weights_only=True`.

- The network is written in plain PyTorch. It reproduces the MONAI U-Net
  exactly, so neither MONAI nor Lightning is needed.
- The tomogram is resampled to (256, 512, 512) for inference and the result is
  resampled back, so the output matches the input voxel for voxel.
- `slab_size` averages each section's prediction with its neighbours' (Hann
  window), as the original package did. Each section is predicted once, so
  this is no slower than `slab_size=1`.
- `device=None` runs on CUDA if available, otherwise the CPU.

Training is not part of this package; it remains in the
[original repository](https://github.com/teamtomo/torch-segment-tomogram-boundaries).

## Plane fit

`fit_slab_planes` fits `z = a*x + b*y + c` to the top and the bottom surface of
a mask (a Hough vote over orientations, then least squares on the inliers), so
stray blobs do not pull the planes. `mask_from_planes` turns the planes back
into a mask and `slab_thickness` gives the perpendicular distance between them
for every (y, x) column.

## Label-free z-range

`find_sample_z_range` needs no network and no training data. Ice and vacuum
above and below the sample look like noise, and the sample has texture and
lateral density contrast. Each ~500 Å patch of each slice is scored against the
quietest slices of the volume; the z-range is the run of slices where many
patches stand out. Gold is masked first and the outer 10 % on each lateral
side, where reconstruction artefacts live, is ignored.

It returns the extent of the visible sample, which is where analysis happens.
It does not try to find where the specimen's density ends. It was checked by
eye on 42 unfiltered tomograms from the CryoET Data Portal at 20-86 Å/px
(lamellae and whole cells). It found the visible sample in about 25 of 27
lamellae and in 9 of 15 cells; in 4 more cells it found part of it.

Known limits:

- Dense cells with little texture can come out too thin.
- The coarsest texture band (800 Å) blurs the edges. On a synthetic slab with
  sharp, high-contrast edges the range ran up to ~500 Å past them.
- With no visible structure there is nothing to find, and the range is
  arbitrary.

Tomograms finer than 20 Å/px are binned before scoring.

