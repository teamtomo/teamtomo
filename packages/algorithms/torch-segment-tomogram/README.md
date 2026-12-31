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

- Input: a `(d, h, w)` tensor and its pixel spacing in Å. The tomogram is
  resampled to the network's pixel spacing and the result is resampled back,
  so the output matches the input voxel for voxel.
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
| mitochondrion, nucleus, cytoplasm | easymode sv2-2.5d | 50 |
| flagellar_motor, type_iv_pilus_machine, type_iv_secretion_system | centre-2.5d (see [Membrane complexes](#membrane-complexes)) | 10 |

`list_features()` describes each feature and gives its network, citation and
documentation link.

## Membrane complexes

`flagellar_motor`, `type_iv_pilus_machine` and `type_iv_secretion_system` are
not easymode networks and do not give a mask of the complex: the probability
peaks at the centre of each complex, so its peaks are particle positions (find
them with [torch-find-peaks](../../primitives/torch-find-peaks)). The networks
were trained on tomograms of bacteria, protein dark.

Because these complexes sit in a membrane, each position can also be aligned.
`membrane_normals` gives the membrane normal at each point, pointing out of the
cell, and `relion_euler_angles` turns the normals into tilt and psi priors for
subtomogram averaging (the rotation about the normal is left at zero):

```python
from torch_find_peaks import find_peaks_3d
from torch_segment_tomogram import (
    membrane_normals,
    predict_probabilities,
    relion_euler_angles,
)

probabilities = predict_probabilities(tomogram, 13.48, "flagellar_motor")
# peaks at least 10 nm apart, highest first: (n, 3) zyx in voxels, and heights
points, heights = find_peaks_3d(
    probabilities, min_distance=100 / 13.48, threshold_abs=0.02, exclusion="sphere"
)
points = points[:50]
normals, planarity = membrane_normals(tomogram, points, pixel_spacing=13.48)
rot, tilt, psi = relion_euler_angles(normals).unbind(1)
```

The normal comes from the tomogram's own density. Pass
`membrane=predict_probabilities(tomogram, 13.48, "membrane")` to take it from
the membrane segmentation wherever that finds a membrane within 15 nm of the
point. `planarity` is near 1 on a single flat sheet and low where no membrane is
resolved.

Measured on held-out tomograms of bacteria, as the number of expert-marked
sites that have one of the 50 highest peaks of their tomogram within 20 nm:

| feature | sites found | tomograms | tta |
|---|---|---|---|
| type_iv_secretion_system | 33 of 40 | 14 | 2 |
| type_iv_pilus_machine | 158 of 171 | 54 | 2 |
| flagellar_motor | 121 of 144 | 97 | 1 |

## How it works

- **Networks.** There are three easymode architectures: a 3D slab U-Net
  (sv2-3d), a 2.5D U-Net with 16 slices in and one out (sv2-2.5d), and a 3D
  residual U-Net with GroupNorm (sv3-3d). They are written in PyTorch from the layer configuration
  stored in the weight files. The weights are read with `h5py`; nothing is
  unpickled and TensorFlow is not needed.
- **Inference.** The sv2 networks run the way `ais segment` runs them: XY-only
  resampling, slab or 2.5D inference, up to 8-fold TTA. The sv3 networks run the
  way `easymode segment` runs them: 3D resampling, tiles of (160, 256, 256) (or (96, 192, 192) on Apple GPUs), up
  to 16-fold TTA. Normalisation, resampling, padding and tiling follow easymode,
  so outputs match easymode's.
- **Membrane complexes.** A smaller 2.5D U-Net of the same family (centre-2.5d)
  runs on 5 nm Z slabs every 3 nm, contrast-stretched and resampled to
  10 Å/px, in tiles of 640 px, with the same up to 8-fold TTA. Its weights are a
  torch state dict, loaded with `weights_only=True`, from their own repository.
  `tile_size` and `tile_overlap` do not apply.
- **Weights.** Downloaded on first use with [pooch](https://www.fatiando.org/pooch)
  from [`mgflast/easymode-v2`](https://huggingface.co/mgflast/easymode-v2) at a
  pinned revision, and checked against their sha256. Files are cached in
  `pooch.os_cache("torch-segment-tomogram")`, or in
  `$TORCH_SEGMENT_TOMOGRAM_CACHE` if that is set. sv2 files are 78 MB (3D) or
  175 MB (2.5D); sv3 files are 516 MB.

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
secretion system), their training and the membrane alignment are the work of
Owens, Hart, Morse & Jensen (manuscript in preparation); `list_features()`
gives the citation. Their weights, training data and licence (BSD-3-Clause) are
described at
[braxtonowens/membrane-complex-finders](https://huggingface.co/braxtonowens/membrane-complex-finders).

The code in this package is BSD-3-Clause licensed.
