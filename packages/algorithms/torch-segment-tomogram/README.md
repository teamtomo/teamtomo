# torch-segment-tomogram

Segment features in cryo-ET tomograms with the best available pretrained
network. You name a feature and get back probabilities or a mask. The choice of
network is made for you, by a hand-curated table.

```python
import torch
from torch_segment_tomogram import list_features, predict_mask, predict_probabilities

tomogram = torch.randn(100, 512, 512)  # (d, h, w)

probabilities = predict_probabilities(tomogram, pixel_spacing=13.48, feature="ribosome")
mask = predict_mask(tomogram, pixel_spacing=13.48, feature="membrane")

for name, info in list_features().items():
    print(name, info.model, info.pixel_spacing, info.citation)
```

- Input: a `(d, h, w)` tensor and its pixel spacing in Å, at any pixel
  spacing. The tomogram is resampled to the network's pixel spacing and the
  result is resampled back, so the output matches the input voxel for voxel.
  XY goes to the network's own pixel spacing (10–50 Å), and slices further
  apart than 10 Å to 10 Å, the slice spacing of easymode's training data (see
  [Binned tomograms](#binned-tomograms)).
- Output: float32 probabilities in [0, 1], or a boolean mask
  (`probabilities > threshold`; by default each feature's
  `default_threshold`). The output is on the input's device.
- `device=None` runs on CUDA, then MPS, then the CPU.
- `tta` sets the number of test-time augmentation passes. The default of 2
  matches easymode.
- Large tiles are fast on a GPU but need several GB of memory. sv3-3d
  networks use tiles of (160, 256, 256), about 15 GB, or (96, 192, 192),
  about 9 GB, on Apple GPUs. On a small machine, pass smaller ones, e.g.
  `tile_size=256, tile_overlap=32` for sv2-3d networks or
  `tile_size=(64, 128, 128)` for sv3-3d networks.

## Features

| feature | network | Å/px |
|---|---|---|
| actin, atp_synthase, chromatin, ferritin, hfimpdh, intermediate_filament, membrane, mip, prohibitin, proteasome, vault | easymode sv2-3d | 10 |
| cytoplasmic_granule, mitochondrial_granule, ice_particle | easymode sv2-3d | 20 |
| ribosome, microtubule, tric | easymode sv3-3d | 10 |
| npc, nuclear_envelope, lipid_droplet, void | easymode sv2-2.5d | 30 |
| sample (= 1 − void) | easymode sv2-2.5d | 30 |
| mitochondrion, nucleus, cytoplasm | easymode sv2-2.5d | 50 |
| flagellar_motor, type_iv_pilus_machine, type_iv_secretion_system | centre-2.5d (see [Membrane complexes](#membrane-complexes)) | 10 |

`list_features()` describes each feature and gives its network, citation and
documentation link.

`sample` asks "where is the sample (lamella or cell)?": it is one minus the
`void` network's probability, with the network run exactly as for `void`. It
works on reconstructions at or near their native pixel spacing. On 43
tomograms from the CZI cryoET data portal at 10–20 Å/px, it marked the
visible lamella in 10000, 10301, 10302, 10456, 10522 and two of three 10476
runs. It marked almost nothing on 10473, 10474, 10512, 10534 and on whole
cells. On three 13.48 Å/px lamellae from dataset 10001 it also marks
ripple-filled empty volume above and below the lamella, so a threshold on the
mask alone is not enough there. At 40–86 Å/px it marked little or nothing in most
runs, but that was measured without resampling z, which now makes `void` work
at 40 Å/px in the two tomograms tested (see [Binned tomograms](#binned-tomograms)).

## Membrane complexes

`flagellar_motor`, `type_iv_pilus_machine` and `type_iv_secretion_system` are
not easymode networks and do not give a mask of the complex: the probability
peaks at the centre of each complex, so its peaks are candidate positions. The
networks were trained on tomograms of bacteria, protein dark, and have not been
tested outside about 10-20 Å/px.

The peaks can be far below the default threshold of 0.5, so use
`predict_probabilities` and take the highest peaks, not `predict_mask`. Many of
them are false, also in tomograms without the complex, so check or classify
them afterwards.

Measured on test tomograms of bacteria, as the number of expert-marked
sites that have one of the 50 highest peaks of their tomogram within 20 nm:

| feature | sites found | tomograms | tta |
|---|---|---|---|
| type_iv_secretion_system | 33 of 40 | 14 | 2 |
| type_iv_pilus_machine | 158 of 171 | 54 | 2 |
| flagellar_motor | 121 of 144 | 97 | 1 |

Of these test tomograms, 25 also have a copy in the training data.

## How it works

- **Networks.** There are three easymode architectures: a 3D slab U-Net
  (sv2-3d), a 2.5D U-Net with 16 slices in and one out (sv2-2.5d), and a 3D
  residual U-Net with GroupNorm (sv3-3d). They are written in PyTorch from the layer configuration
  stored in the weight files. The weights are read with `h5py`; nothing is
  unpickled and TensorFlow is not needed.
- **Inference.** The sv2 networks run the way `ais segment` runs them: XY
  resampling, slab or 2.5D inference, up to 8-fold TTA. z is also resampled, to
  10 Å if it is coarser, which Ais does not do (`z_spacing=None` turns this off). The sv3 networks run the
  way `easymode segment` runs them: 3D resampling, tiles of (160, 256, 256) (or (96, 192, 192) on Apple GPUs), up
  to 16-fold TTA. Normalisation, resampling, padding and tiling follow easymode,
  so outputs match easymode's (for sv2 networks, with `z_spacing=None`).
- **Membrane complexes.** A smaller 2.5D U-Net of the same family (centre-2.5d)
  runs on 5 nm Z slabs every 3 nm, contrast-stretched and resampled to
  10 Å/px, in tiles of 640 px, with the same up to 8-fold TTA. Its weights are a
  torch state dict, loaded with `weights_only=True`, from their own repository.
  `tile_size`, `tile_overlap` and `z_spacing` do not apply.
- **Weights.** Downloaded on first use with [pooch](https://www.fatiando.org/pooch)
  from [`mgflast/easymode-v2`](https://huggingface.co/mgflast/easymode-v2) at a
  pinned revision, and checked against their sha256. Files are cached in
  `pooch.os_cache("torch-segment-tomogram")`, or in
  `$TORCH_SEGMENT_TOMOGRAM_CACHE` if that is set. sv2 files are 78 MB (3D) or
  175 MB (2.5D); sv3 files are 516 MB.

## Binned tomograms

All easymode networks were trained on slices 10 Å apart; for networks at 20,
30 or 50 Å/px only XY was binned. easymode and Ais currently (December 2026)
resample inputs to sv2 networks in XY only, so a tomogram binned past 10 Å/px
reaches them with squashed z, and several of them then miss much of what they
find at 10 Å/px. `predict_probabilities` and `predict_mask` therefore resample z to 10 Å for sv2 networks if it is coarser, and back afterwards. Pass
`z_spacing=None` to leave z as it is, as they do. sv3 networks are not affected:
they resample all three axes to 10 Å.

On EMPIAR-10499 TS_05 and TS_09, reconstructed with torch-reconstruct-tomogram
at 10, 20 and 40 Å/px, the share of the volume `void` leaves as sample was:

| | 10 Å/px | 20 Å/px | 40 Å/px |
|---|---|---|---|
| z left as it is (easymode) | 41%, 19% | 33%, 4% | 6%, 0% |
| z resampled to 10 Å (default) | 41%, 19% | 42%, 22% | 44%, 22% |

At 40 Å/px the resampled masks agree with the 10 Å/px ones with Dice 0.76 and
0.77; without resampling, 0.26 and 0.

Six 10 Å/px tomograms from the CZI cryoET data portal (datasets 10476, 10522
and 10534), binned by mean pooling: Dice against the same network's output on
the unbinned tomogram, with z left as it is → resampled.

| | 2× (20 Å/px) | 4× (40 Å/px) |
|---|---|---|
| actin | 0.66 → 0.83 | 0.02 → 0.54 |
| cytoplasm | 0.84 → 0.91 | 0.64 → 0.83 |
| ice_particle | 0.74 → 0.62 | 0.26 → 0.52 |
| membrane | 0.50 → 0.89 | 0.01 → 0.62 |
| mitochondrion | 0.95 → 0.97 | 0.90 → 0.94 |
| npc | 0.41 → 0.88 | 0.00 → 0.90 |
| nucleus | 0.91 → 0.92 | 0.81 → 0.79 |
| void | 0.84 → 0.93 | 0.90 → 0.90 |

Resampling helps most networks, but `ice_particle` gets worse at 2×.

Tomograms finer than 10 Å/px keep their slices, because resampling can hurt
there: at 6.8 Å/px, `void`'s agreement with its 10 Å/px result fell from 0.93
to 0.83 (TS_05) and from 0.76 to 0.24 (TS_09).

## Agreement with easymode

The slow tests compare against outputs of the original TensorFlow code on a
crop of [CZI cryoET data portal](https://cryoetdataportal.czscience.com)
dataset 10000, run TS_026:

- sv2 networks match to float32 precision.
- sv3 networks also match exactly in float64. In float32, TensorFlow's
  GroupNorm drifts slightly, so easymode's own output differs from the exact
  result by about 1% of thresholded voxels. This port is the closer of the two.

The golden-generation script is `scripts/make_goldens.py`. It runs the
reference code from easymode/Ais checkouts and is not part of the package. To
run the slow tests, point `TORCH_SEGMENT_TOMOGRAM_GOLDENS` at its output and
use `pytest -m slow`.

## Credits

The networks, their training data, their training and their weights are the
work of the easymode authors (Mart So-Last and colleagues). This package
reimplements the networks and their inference schemes in PyTorch.

- easymode: <https://github.com/mgflast/easymode>,
  docs: <https://mgflast.github.io/easymode>
- weights: <https://huggingface.co/mgflast/easymode-v2>. The model card gives
  their licence as GPL-3.0. They are fetched from there at runtime and not
  redistributed.
- Ais (trains and runs the sv2 models): <https://github.com/bionanopatterning/Ais>

**If you use them, please cite:**

- So-Last, Hale, Burt & Allegretti (2026). *easymode: general pretrained
  networks for cellular cryo-ET.* bioRxiv.
  [10.64898/2026.05.19.726344](https://doi.org/10.64898/2026.05.19.726344)
- For features that use sv2 models (all except ribosome, microtubule and TRiC),
  also cite Ais: Last *et al.* (2024). *Ais: streamlining segmentation of
  cryo-electron tomography datasets.* eLife.
  [10.7554/eLife.98552](https://doi.org/10.7554/eLife.98552)

The membrane-complex networks (flagellar motor, type IV pilus machine, type IV
secretion system) and their training are the work of Owens, Hart, Morse & Jensen
(manuscript in preparation). The weights are their own; only the U-Net
architecture is easymode's, so please cite easymode as well. `list_features()`
gives both citations. Their weights, training data and licence (BSD-3-Clause) are
described at
[braxtonowens/membrane-complex-finders](https://huggingface.co/braxtonowens/membrane-complex-finders).

The code in this package is BSD-3-Clause licensed.
