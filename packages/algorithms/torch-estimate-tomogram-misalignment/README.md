# torch-estimate-tomogram-misalignment

[![License](https://img.shields.io/pypi/l/torch-estimate-tomogram-misalignment.svg?color=green)](https://github.com/teamtomo/teamtomo/raw/main/packages/algorithms/torch-estimate-tomogram-misalignment/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-estimate-tomogram-misalignment.svg?color=green)](https://pypi.org/project/torch-estimate-tomogram-misalignment)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-estimate-tomogram-misalignment.svg?color=green)](https://python.org)

Score how well a cryo-ET tomogram's tilt series was aligned, in PyTorch.

This is a TensorFlow-free port of `easymode score`, easymode's tilt-series
misalignment scorer. It runs the patch-scoring network from
[MissAlignment](https://github.com/warpem/miss-alignment), with weights that
Mart So-Last pretrained for [easymode](https://github.com/mgflast/easymode) on
54 datasets: purified specimens, cellular and tissue lamellae, and whole-cell
peripheries. See [Credits](#credits).

## Usage

There are two entry points: one for a whole tomogram, one for a single local
patch.

```python
import mrcfile
import torch
from torch_estimate_tomogram_misalignment import (
    estimate_patch_misalignment,
    estimate_tomogram_misalignment,
)

# whole tomogram: easymode's `score`
tomogram = torch.as_tensor(mrcfile.read("TS_01.mrc"))  # (z, y, x)
result = estimate_tomogram_misalignment(tomogram, pixel_spacing=10.0)

result.score              # tomogram score: lower = better aligned
result.spread             # precision-weighted std of the patch scores
result.patch_scores       # (n,) per-patch scores
result.patch_centers      # (n, 3) patch centres, zyx voxels of the input

# one local patch (subvolume), at any pixel spacing
patch = tomogram[100:196, 300:396, 300:396]
p = estimate_patch_misalignment(patch, pixel_spacing=10.0)
p.score, p.log_precision  # 0-dim tensors
```

`estimate_patch_misalignment` resamples the patch to 10 Å/px. It keeps the
central 96³ voxels and reflect-pads any shorter axis. So the network sees a
960 Å cube: pass about that much (96 px at 10 Å, 192 px at 5 Å). Its score is
differentiable with respect to the patch, which allows MissAlignment-style
optimisation through a differentiable reconstruction. A patch cut from the
tomogram's patch grid gets the same score as the matching entry of
`patch_scores`.

The weights (27 MB) are downloaded from Hugging Face on first use, checked
against a pinned sha256 and cached in `pooch.os_cache("torch-estimate-tomogram-misalignment")`.
Set `TORCH_ESTIMATE_TOMOGRAM_MISALIGNMENT_CACHE` to use another directory.

Options (both functions):

- `iteration` (default 8) selects one of the eight pretrained networks; see below.
- `tta` (1 to 8, default 1, as in easymode) averages each patch over that many
  axis flips. The networks were trained with random flips of all three axes.
- `device` sets where to compute. It defaults to the input's device.
- `model` lets you supply your own `MisalignmentScorer`.

Give it a plain reconstruction (weighted back-projection or similar) at any
pixel spacing; it is resampled to 10 Å/px. easymode recommends against denoised
or otherwise filtered volumes, because the network was trained on raw
reconstructions.

## Speed on GPUs

On CUDA and MPS, `96^3` patches run on Mojo kernels that fuse each block's convolution,
normalisation and activation, in both the forward pass and the gradient with
respect to the patch. They need frozen weights, as `load_pretrained_model` returns
them, and give first derivatives only. Everything else (CPU, other patch
sizes, training the network) runs in plain PyTorch.

The kernels have been tested on MPS but not on CUDA, where they give a warning. To run
everything in plain PyTorch, set an environment variable:

```bash
export TORCH_ESTIMATE_TOMOGRAM_MISALIGNMENT_KERNELS=off
```

## What the score means

1. The tomogram is resampled to 10 Å/px (linear interpolation, as `scipy.ndimage.zoom(order=1)`).
2. The central 96 slices are cut into 96×96×96 patches overlapping by about 10%,
   and each patch is normalised to zero mean and unit variance.
3. The network gives each patch two numbers:
   - an alignment penalty (the patch score);
   - a log precision, the network's confidence in that score. It is low for
     featureless patches such as empty ice or vacuum.
4. The tomogram score is the mean of the patch scores, weighted by precision.

The score is a **relative** measure. The network was trained with a triplet
ranking loss to give a well-aligned reconstruction of a region a lower score
than a deliberately misaligned reconstruction of the same region. It was never
trained to an absolute scale, so:

- Lower means better aligned.
- Differences are meaningful between reconstructions of the same tilt series
  (for example, two alignments) and, roughly, between tomograms of similar
  samples. There is no universal "good" threshold.
- Compare only scores made with the same `iteration`: each network has its own
  offset.

`spread` and `effective_patches` show how much the patches agree and how many
of them carry weight. `patch_scores` with `patch_centers` give a coarse map of
where the alignment is worse, for example at the edges of a field of view with
local deformation.

### Which network (`iteration`)

MissAlignment aligns iteratively: step *k* of its schedule uses the network
trained in iteration *k*. The pretrained networks follow this schedule
(`inference_config.yaml` in the weights archive):

| iteration | tilt series pixel spacing | alignment step |
|---|---|---|
| 1 | 30 Å (downsample 3) | anchoring |
| 2 | 20 Å (downsample 2) | anchoring |
| 3–4 | 10 Å | global per-tilt shifts |
| 5–8 | 10 Å | 3×3 local warp |

Each network is trained on data that the previous ones have already aligned,
so the later networks are the most sensitive to small errors. The default,
iteration 8, is the final 10 Å network. easymode's own `score` command loads a
separate Keras file (`misalignment.h5`) that is not published in the easymode-v2
repository at the pinned revision. Which iteration it corresponds to has not
been confirmed.

## Fidelity to easymode

- **Network:** identical to MissAlignment's `Compact3DConvNet` (0 difference in
  float32 on the same input).
- **Pipeline:** checked against easymode's own Keras model and `score_volume`
  in TensorFlow 2.18, with the same weights, on real and synthetic tomograms.
  - Patch grids and patch counts are identical.
  - Patch scores agree to ≤ 6e-4, and tomogram scores to ≤ 2e-4, at magnitudes
    of about 10–20 (float32 round-off).
- **Golden tests:** goldens from that TensorFlow run are in
  `tests/data/easymode_score_golden.json` and are checked by the slow tests
  (`pytest -m slow`).

Two small deliberate differences:
- Pixel spacing is a required argument; easymode reads it from the MRC header.
- easymode's fallback of treating a spacing of ≤ 1 Å as 10 Å is not reproduced.

Like easymode, the tomogram is resampled without anti-aliasing.

MRC reading, batching over files and writing STAR tables are left to the
caller.

## Credits

The method and the network architecture are from **MissAlignment**:
- code: [warpem/miss-alignment](https://github.com/warpem/miss-alignment), BSD-3-Clause
- paper: Chaillet, van Loenhout, Leung, Burt & Tegunov (2026), *MissAlignment
  teaches itself better cryo-ET tilt-series alignment by making it worse*,
  bioRxiv, [10.64898/2026.04.29.721716](https://doi.org/10.64898/2026.04.29.721716)

The pretrained weights and the tomogram-scoring procedure are from **easymode**,
by Mart G. F. So-Last:
- code: [mgflast/easymode](https://github.com/mgflast/easymode)
- docs: [easymode MissAlignment page](https://mgflast.github.io/easymode/models/missalignment/)
- paper: So-Last, Hale, Burt & Allegretti (2026), *easymode: general pretrained
  networks for cellular cryo-ET*, bioRxiv,
  [10.64898/2026.05.19.726344](https://doi.org/10.64898/2026.05.19.726344)

The weights are Mart So-Last's and are not redistributed by this package. They
are downloaded at runtime from
[`mgflast/easymode-v2`](https://huggingface.co/mgflast/easymode-v2/tree/709480cd98f050e5e978da7b98064dcfd3a7a32a/missalignment),
pinned to revision `709480cd98f050e5e978da7b98064dcfd3a7a32a` (file
`missalignment/easymode_missalignment.zip`, sha256 `7cae259a…`). The model card
states their licence as **GPL-3.0**.

If you use this package, please cite MissAlignment first and easymode as well,
as the easymode docs ask. The same information is available in code as
`torch_estimate_tomogram_misalignment.CREDITS`.

This package's own code is BSD-3-Clause. The network is written from
MissAlignment's BSD-3 architecture. easymode's GPL code was used only as an
external reference for checking parity and is not included.
