# ttts-level-sample

Level the sample of a cryo-ET tilt series: make it flat, and centred in z, in
the reconstruction.

```python
from torch_reconstruct_tomogram import reconstruct_tomogram
from torch_cryo_image_models import TiltSeries
from ttts_level_sample import level_sample

tilt_series = TiltSeries.from_aretomo_output("TS_01.aln", pixel_spacing=1.7)
result = level_sample(tilt_series)

result.stage2tomo      # the fitted (4, 4) stage -> tomogram transform
result.tilt_series     # a copy of tilt_series with that stage2tomo
result.slab.tilt       # how far the sample was from flat, in degrees
result.slab.offset     # how far it was from the tomogram centre, in Å
result.slab.thickness  # sample thickness in Å; add a margin for a reconstruction depth

tomogram = reconstruct_tomogram(result.tilt_series, volume_shape, sidelength=128)
```

## What it changes

**Only `stage2tomo`**, the transform that places the tomogram relative to the
stage (see the coordinate spaces and gauge freedoms in the `TiltSeries`
docstring):

```text
new stage2tomo = levelling @ old stage2tomo
levelling      = T(-offset along z) @ R(sample normal -> z)
```

- The tilt angles, tilt axis, x-tilts, shifts, scales, local shifts and images
  are the input's, and the input is not modified. No other frame or offset is
  introduced.
- Every piece of sample projects to the same detector positions as before, so
  the alignment is as good as it was. Anything that uses the returned tilt
  series (reconstruction, projection, subvolumes) sees the levelled sample.
- Coordinates picked in a tomogram of the *input* tilt series move with
  `result.levelling`: `(levelling[:3, :3] @ zyx) + levelling[:3, 3]`, in Å
  relative to the tomogram centre.
- The rotation is the smallest one that makes the sample flat, so the sample is
  not turned in-plane. The shift is along z only.

## How it works

1. `level_sample` reconstructs a binned tomogram with torch-reconstruct-tomogram
   (20 Å voxels, 3000 Å deep by default). `depth` should hold the tilted sample
   with some space around it, but not much more: the network misses much of the
   sample in a tomogram that is mostly empty.
2. `segment_sample` marks the sample: the voxels that the `void` network of
   torch-segment-tomogram does *not* mark as outside the sample.
3. `fit_sample_slab` fits two parallel planes to the top and bottom of the mask
   with a robust estimator. Ice contamination, holes and false positives are
   down-weighted, and surfaces cut off by the end of the volume are left out.
4. `refine_sample_slab` refines that slab against the tomogram: it finds the
   slab near it that best separates voxels with high local contrast (sample) from
   voxels with low local contrast (empty). This matters because the network works
   slice by slice in z and flattens tilted surfaces.
5. `levelling_transform` turns the slab into the levelling transform.

To use your own segmentation, call `fit_sample_slab`, optionally
`refine_sample_slab`, and `levelling_transform`, and compose the result onto
`stage2tomo` yourself.

## What to expect

Tested on a FIB lamella (HeLa) and three plunge-frozen series of EMPIAR-10499,
against references the method does not see: the plane of Warp's CTF fit, and two
parallel planes through the gold beads on the two surfaces of the ice.

| tilt series | reference tilt | fitted tilt | left, by the reference | found by a second run |
|---|---|---|---|---|
| lamella | 9.4° | 9.4° | 0.2° | 0.1° |
| TS_01 | 6.7° (17 beads) | 6.7° | 3.3° | 0.6° |
| TS_02 | 2.2° (9 beads) | 1.4° | 2.1° | 0.4° |
| TS_03 | 5.9° (8 beads, one on the bottom) | 3.1° | 3.2° | 0.6° |

On TS_01 and TS_02 what is left is mostly tilt around the tilt axis, probably
because the missing wedge blurs the surfaces in that direction.

## Limits

- The model is one flat slab. A sample that is bent, or wedge-shaped, is levelled
  on average.
- A second run on the result shows whether the fit is consistent, not whether it
  is right. Look at XZ and YZ slices.

## Credits

The `void` network, its training data, its training and its weights are the work
of the easymode authors, Mart G. F. So-Last and colleagues. It was trained with
Ais and is run by
[torch-segment-tomogram](https://github.com/teamtomo/teamtomo/tree/main/packages/algorithms/torch-segment-tomogram),
which downloads the weights (175 MB) on first use.

- easymode: <https://github.com/mgflast/easymode>
- weights: <https://huggingface.co/mgflast/easymode-v2>. The model card gives
  their licence as GPL-3.0; they are not redistributed here.
- Ais: <https://github.com/bionanopatterning/Ais>

**If you use this package, please cite:**

- So-Last, Hale, Burt & Allegretti (2026). *easymode: general pretrained
  networks for cellular cryo-ET.* bioRxiv.
  [10.64898/2026.05.19.726344](https://doi.org/10.64898/2026.05.19.726344)
- Last *et al.* (2024). *Ais: streamlining segmentation of cryo-electron
  tomography datasets.* eLife.
  [10.7554/eLife.98552](https://doi.org/10.7554/eLife.98552)

The code in this package is BSD-3-Clause licensed.
