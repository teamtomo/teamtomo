# torch-minimize-learned-misalignment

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
from torch_tilt_series import from_warp_xml
from torch_minimize_learned_misalignment import minimize_learned_misalignment

tilt_series = from_warp_xml("TS_01.xml", pixel_spacing=10.0, apply_local_shifts=False)
images = torch.as_tensor(mrcfile.read("TS_01_10.00Apx.mrc"))  # (n_tilts, h, w), 10 Å/px

result = minimize_learned_misalignment(tilt_series, images, sample_thickness=1500.0)
result.tilt_series  # refined alignment (translations + movement grid)
result.movement_nodes  # (n_tilts, 2, 3, 3) Warp GridMovementX/Y node values, Å
```

## Schedule

By default the schedule is the one the eight pretrained networks were trained
for (`PRETRAINED_SCHEDULE`). Step *k* uses network `iter<k>`:

| step | pixel spacing | mode |
|---|---|---|
| 1 | 30 Å | per-tilt translations with anchoring |
| 2 | 20 Å | per-tilt translations with anchoring |
| 3, 4 | 10 Å | per-tilt translations |
| 5-8 | 10 Å | 3x3 per-tilt movement grid (Warp `GridMovementX/Y`) |

## Fidelity to MissAlignment

The input to the networks matches upstream:
- **Subvolumes:** reconstructed with `weighting="clamped"` and
  `gridding_correction=False`. On a 41-tilt test series these matched
  warpylib's `reconstruct_subvolumes_single` voxel for voxel (correlation
  1.0000), and per-patch scores agreed within 0.015 on all eight networks.
- **Image preprocessing:** reproduces warpylib's `preprocess_tilt_data` to
  float precision. This includes its float32 closed-form plane fit, which is
  numerically inaccurate on large images but is what the networks were
  trained on. Pass `plane_fit="lstsq"` for an accurate fit.

The optimisation follows upstream as well:
- one LBFGS step per optimisation, with the strong-Wolfe line search;
- the same anchoring rounds;
- recentring on the zero tilt;
- the same loss: the returned value is the precision-weighted mean score, and
  the gradient is that of `sum(score * precision)` weighted per batch. The two
  are deliberately inconsistent, because upstream has it so.

Deviations from upstream:
- **Image size at coarse steps:** images are centre-cropped by fewer than
  `2 * downsample` pixels so the downsampled size is exact. warpylib keeps the
  full image and corrects the resulting scale per axis.
- **Recentring:** solved exactly in the series' projection geometry.
- **Scope:** spline and volume-warp modes are not ported.

## Credits

- **Method and scoring network:** MissAlignment, Marten Chaillet *et al.*
  (BSD-3-Clause).
- **Pretrained weights:** Mart G. F. So-Last, easymode (GPL-3.0). They are
  downloaded at runtime and never bundled; see
  `torch-estimate-tomogram-misalignment`.
- **Reference implementation the subvolume conventions were matched to:**
  warpylib, Dimitry Tegunov (MIT).
