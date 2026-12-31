# ttts-pick-from-segmentation

Turn the segmentation of a tomogram into particle positions, with whatever the
segmentation says about their orientations.

```python
import starfile
from torch_segment_tomogram import predict_probabilities
from ttts_pick_from_segmentation import pick_from_segmentation

# tomogram: reconstructed from tilt_series at 10 Angstroms per voxel
membrane = predict_probabilities(tomogram, pixel_spacing=10.0, feature="membrane")
picks = pick_from_segmentation(membrane, tilt_series, 10.0, "membrane")
starfile.write(picks.to_star("TS_01"), "membrane.star")
```

The table `PICKERS` says how each feature of `torch-segment-tomogram` is picked:

| kind | features | z axis of each pick |
|---|---|---|
| blob | ribosome, TRiC, ferritin, proteasome, prohibitin, ATP synthase, vault, NPC, granules | unknown |
| peak | flagellar motor, type IV pilus machine, type IV secretion system | unknown |
| surface | membrane, nuclear envelope | normal of the surface |
| filament | microtubule, MIP, actin, intermediate filament, hfIMPDH | along the filament |
| region | nucleus, cytoplasm, void, ... | none: use it as a mask |

For anything else, pass a `Picker`. The kind "shell" is for closed shells, such as
virus-like particles. It fits the whole shell, including the top and bottom that the
missing wedge hides, and picks there too:

```python
particles = Picker("shell", {"distance": 40, "radii": (300, 900)})
picks = pick_from_segmentation(membrane, tilt_series, 10.0, particles)
```

- Positions are zyx Angstroms in the tomogram space of the tilt series, from the
  tomogram's centre, voxel `size // 2`. `stage_positions` are in stage space.
- After `stage2tomo` changes, such as by `ttts-level-sample`, `picks.in_tomogram_of`
  gives the same places in the new tomogram.
- The angle about the z axis is never known. It is random in `Picks.rotations`.
- `orient_to_surface` gives picks in or on a membrane its normal.
- `orient_to_density` gives picks in a cell's membrane its normal from the tomogram's own
  density, pointing out of the cell.
- `Picks.search_mask` is true near the picks, to search for a template only there. That
  is how blobs can get orientations.
- `picks.to_star` writes a RELION 5 particle table.

Complexes in the membrane of a bacterium get their normals from the density:

```python
motors = predict_probabilities(tomogram, 10.0, "flagellar_motor")
picks = pick_from_segmentation(motors, tilt_series, 10.0, "flagellar_motor")
picks, planarity = orient_to_density(picks, tomogram, 10.0)
rotations = picks.rotations()  # (n, 3, 3) zyx, z to the normal, random about it
```

`planarity` is near 1 on a single flat sheet and low where no membrane is resolved.

## How it picks

- **Blob:** the segmentation is smoothed at the size of the particle. Each maximum is a
  particle, so particles that touch are still separated.
- **Peak:** these networks peak at the centre of each complex. The 50 highest peaks are
  kept. They are candidates: many are false, also where the complex is absent.
- **Surface:** smoothed, a sheet becomes a ridge. Its curvature gives the normal and the
  middle at each voxel. Points at least `distance` apart are kept.
- **Shell:** spheres are found from the normals, then a smooth closed surface is fitted.
- **Filament:** a tube becomes a ridge along its centreline. Points on it are joined end
  to end where their directions agree, across gaps and past crossings.

## Accuracy

Measured on easymode's segmentations at 10 Å per voxel, or 24 Å for HIV-1.

| data | reference | found | picks on a reference | median error |
|---|---|---|---|---|
| ribosomes, CZI 10302 | published | 96% of 270 | 76% | 17 Å |
| apoferritin, EMPIAR-10491 | our template matching | 94% of 541 | 99% | 7 Å |
| microtubules, CZI 10302 | published | 99% of 4292 dimers | 98% | 0.5° axis, 7 Å centre |
| HIV-1 shells, EMPIAR-10164 (3 tilt series) | published | 80–99% | 87–99% | 5–7° normal |

Found means a pick within 100 Å, 60 Å for apoferritin and 150 Å for microtubules.
The ribosome diameter and the shells' `min_coverage` were chosen on these data. The
ribosome error leaves out a constant offset between the two definitions of the centre.
The other features have not been tested on real data.

### Compared with `easymode pick`

[easymode](https://github.com/mgflast/easymode) picks from its own segmentations, with
[Ais](https://github.com/mgflast/Ais). On the same three volumes, without its margin at
the edges, and for blobs with the best `--spacing` of those we tried (half a diameter):

| | easymode: found | on a reference | error | here: found | on a reference | error |
|---|---|---|---|---|---|---|
| ribosomes | 92% | 78% | 32 Å | 96% | 76% | 17 Å |
| apoferritin | 95% | 91% | 20 Å | 94% | 99% | 7 Å |
| microtubules | 99% | 97% | 0.5°, 12 Å | 99% | 98% | 0.5°, 7 Å |

- Both find the same particles and the same five microtubules. Its default binning of 2
  is behind part of its larger errors: without it, apoferritin is at 96%, 96% and 12 Å.
- Both take seconds. easymode took 0.8 to 1.2 s per volume, and this package 0.1 to 9 s.
- This package adds membranes and shells with normals, a size for every feature,
  filaments that continue across gaps (in a synthetic test easymode split a filament at
  a 200 Å gap), and picks that follow the tilt series' `stage2tomo`.
- easymode adds a command line that picks many tomograms in parallel, a constant twist
  along filaments, their curvature, and labels where they branch. Use it for those.

## Credits

Picking particles and filaments from these segmentations was done first in easymode and
Ais. The methods here were designed separately and share no code with them.

The normals from density are the work of Braxton Owens, and so are the networks of the
three features that use them, by Owens, Hart, Morse & Jensen (in preparation).

The other segmentation networks are easymode's, by Mart So-Last and colleagues, through
[`torch-segment-tomogram`](../../algorithms/torch-segment-tomogram). Please cite So-Last,
Hale, Burt & Allegretti (2026), *easymode: general pretrained networks for cellular
cryo-ET*, bioRxiv [10.64898/2026.05.19.726344](https://doi.org/10.64898/2026.05.19.726344).
