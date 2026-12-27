# torch-tilt-selection

Find bad images in cryo-ET tilt series, so they can be left out of alignment
and reconstruction.

Each image is compared with a reference image of the same tilt series by a
small neural network, which scores it from 0 (exclude) to 1 (keep). The network
is the `select_tilts` network of
[easymode](https://github.com/mgflast/easymode), by Mart So-Last.

```python
import torch
from torch_tilt_selection import score_tilts, select_tilts

images = torch.randn(41, 4092, 5760)  # (tilt, h, w), motion corrected, unaligned

scores, keep = select_tilts(images, pixel_spacing=1.7)  # threshold=0.5
good_images = images[keep]

scores = score_tilts(images, pixel_spacing=1.7)  # only the scores
```

- **Reference.** By default this is the middle image, the one nearest 0° when
  images are sorted by tilt angle. Otherwise pass `reference_index`, normally
  that of the first image acquired. The reference is always kept. It has to be
  a good, low-tilt image: with a -60° reference, the network rejects most of
  the good images of some tilt series.
- **Pixel spacing.** The network takes images binned 16x from the detector
  pixels, whatever their size in Å, and its scores are unreliable at other
  scales. If your images are already binned, or are in super-resolution, also
  pass the spacing of the physical detector pixels, e.g. `pixel_spacing=10,
  detector_pixel_spacing=1.7`. Don't crop the images.
- **Test-time augmentation.** `tta=8` averages the scores over rotated and
  mirrored copies.
- `device=None` runs on CUDA, then MPS, then the CPU. Full-size images are moved
  there one at a time.

## What it finds

easymode calls this network experimental, and it was trained without a
validation set. Look at what it drops before relying on it. In our tests:

| images | result |
|---|---|
| EMPIAR-10499, 10 tilt series (410 images) | 1 image dropped, at +60° with a grid bar entering the field of view |
| EMPIAR-10164, 5 tilt series (201 images) | 2 images dropped, both blank |
| blank images, or a quarter of the image blocked (simulated) | dropped, score 0.00 |
| 300 Å of drift, or a shift by half the field of view (simulated) | almost always **kept** |

So use it to find blank and obstructed images, not blurred ones or ones that
have moved off target.

## Agreement with easymode

On EMPIAR-10499, scores match those of `easymode select_tilts` 1.2.10 to the 4
decimals it writes, with the same images dropped, once the images are trimmed
to a multiple of 16 pixels. Where the binned image has an even height or width,
Nyquist terms are treated differently and scores differ by up to 0.01.

Without that trimming, easymode 1.2.10 crops the Fourier transform off-centre,
which adds fringes to the binned images: it then drops every image but the
reference in all 10 tilt series (3838 x 3710 pixels). This package trims images
itself, so it is not affected.

## Credits

The network, its training data, its training and its weights are the work of
Mart G. F. So-Last. This package reimplements the network and its inference
scheme in PyTorch, with his permission.

- easymode: <https://github.com/mgflast/easymode>
- weights: `tilt.h5` (21 MB) in
  [`mgflast/easymode-v2`](https://huggingface.co/mgflast/easymode-v2). The model
  card gives their licence as GPL-3.0. They are not redistributed here: they are
  downloaded on first use at a pinned revision, checked against their sha256,
  and cached in `pooch.os_cache("torch-tilt-selection")`, or in
  `$TORCH_TILT_SELECTION_CACHE` if that is set. They are read with `h5py`;
  TensorFlow is not needed.

**If you use this package, please cite:**

- So-Last, Hale, Burt & Allegretti (2026). *easymode: general pretrained
  networks for cellular cryo-ET.* bioRxiv.
  [10.64898/2026.05.19.726344](https://doi.org/10.64898/2026.05.19.726344)

The code in this package is BSD-3-Clause licensed.
