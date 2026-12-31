# torch-tsa-minimize-learned-misalignment

Refine a cryo-ET tilt-series alignment by minimising a *learned* misalignment
score. This is a PyTorch port of the alignment loop of
[MissAlignment](https://github.com/warpem/miss-alignment) (Chaillet *et al.*).
It is built on teamtomo's differentiable subvolume reconstruction and the
pretrained [easymode](https://mgflast.github.io/easymode/) scoring networks
packaged in `torch-estimate-tomogram-misalignment`.

At each step, patches that cover the tomogram are reconstructed through the
current alignment, and each patch is scored by a 3D CNN trained to tell
well-aligned reconstructions from misaligned ones. The precision-weighted mean
score is minimised with LBFGS, with gradients taken through the reconstruction
back to the alignment parameters.

```python
import mrcfile
import torch
from torch_tilt_series import from_aretomo_output
from torch_tsa_minimize_learned_misalignment import minimize_learned_misalignment

tilt_series = from_aretomo_output("TS_01.aln", pixel_spacing=10.0)
images = torch.as_tensor(mrcfile.read("TS_01_10.00Apx.mrc"))  # (n_tilts, h, w), 10 Å/px

result = minimize_learned_misalignment(tilt_series, images, sample_thickness=1500.0)
result.tilt_series  # refined alignment (translations + movement grid)
result.movement_nodes  # (n_tilts, 2, 3, 3) movement node values (x, y), Å
```

## Schedule

By default the schedule is the one the eight pretrained networks were trained
for (`PRETRAINED_SCHEDULE`). Step *k* uses network `iter<k>`:

| step | pixel spacing | mode |
|---|---|---|
| 1 | 30 Å | per-tilt translations with anchoring |
| 2 | 20 Å | per-tilt translations with anchoring |
| 3, 4 | 10 Å | per-tilt translations |
| 5-8 | 10 Å | 3x3 per-tilt movement grid |

`SHORT_SCHEDULE` runs steps 1, 2, 3, 5 and 6 only. On one 41-tilt series
(EMPIAR-10499 TS_01, M4 Pro, `chunk_size=8`) it took 255 s instead of 395 s, and
the ribosome average from its alignment (455 ribosomes) matched the full
schedule's: mean FSC with EMD-11650 over 16-8 Å of 0.228 against 0.230, paired
difference -0.002 ± 0.003 (jackknife over ten groups of ribosomes; two runs of
the full schedule differ by 0.000 ± 0.001). Along the full schedule the average
scored 0.122 after step 2, 0.142 after step 4, 0.227 after step 5 and 0.229 after
step 6: the first movement-grid step does most of the work, and steps 7 and 8
change the alignment but not the average.

## Fidelity to MissAlignment

The input to the networks matches upstream:
- **Subvolumes:** 2x oversampled, without CTF, reconstructed with
  `gridding_correction=False`, `cos_tilt_weighting=False` and
  `weight_floor=1.0`. On a 41-tilt test series, per-patch scores agreed with MissAlignment's within 0.015 on all
  eight networks.
- **Image preprocessing:** Fourier downsampling, then per image: plane
  subtraction, 128 px mirror padding with a raised-cosine edge, a hard
  high-pass at one period per patch, and normalisation to mean 0, std 1.

The optimisation follows upstream as well:
- one LBFGS step per optimisation, with the strong-Wolfe line search;
- the same anchoring rounds;
- recentring on the zero tilt;
- the same loss: the returned value is the precision-weighted mean score, and
  the gradient is that of `sum(score * precision)` weighted per batch. The two
  are deliberately inconsistent, because upstream has it so.

Deviations from upstream:
- **Image size at coarse steps:** images are centre-cropped by fewer than
  `2 * downsample` pixels so the downsampled size, and the pixel spacing, are
  exact. Upstream keeps the full image and corrects the scale per axis.
- **Recentring:** solved exactly in the series' projection geometry.
- **Scope:** spline and volume-warp modes are not ported.

## Speed and memory

The defaults follow upstream. These options of `minimize_learned_misalignment`
trade a little of that for speed, except `chunk_size`, which changes neither the
loss nor the gradient:

- `sample_mask`, `min_sample_fraction`: skip patches with too little sample in
  them, given a map of where the sample is (e.g. a segmentation).
- `precision_kept`: before each optimisation, keep only the patches holding this
  fraction of the total precision.
- `lbfgs_options`, `anchoring_tilts_per_round`: fewer loss evaluations.
- `chunk_size`: patches per forward and backward pass.

## Known limitation: steep tilts

The steepest tilts are only weakly constrained by the score, so where they end
up depends on the starting alignment. On one 41-tilt series (10 Å/px), we ran
the schedule from the original alignment and from the same alignment with
20 Å (2 px) random shifts per tilt, then compared the two results after
removing the overall 3D shift, which the score cannot see:

| after step | RMS difference, all tilts | without the +57° and +60° tilts |
|---|---|---|
| start | 25.2 Å | 25.5 Å |
| 4 | 16.9 Å | 0.7 Å |
| 8 | 20.3 Å | 4.3 Å |

So most of the remaining difference of about 2 px comes from two tilts. This is
the behaviour of the method, not of the port: from the original alignment,
MissAlignment's own code moves the +60° tilt by about 95 Å over steps 1-2, as
this package does. Check the steepest tilts after refinement, and consider
excluding them if they have moved far.

## Credits

- **Method and scoring network:** MissAlignment, Marten Chaillet *et al.*
  (BSD-3-Clause).
- **Pretrained weights:** Mart So-Last, easymode (GPL-3.0). They are
  downloaded at runtime and never bundled; see
  `torch-estimate-tomogram-misalignment`.
