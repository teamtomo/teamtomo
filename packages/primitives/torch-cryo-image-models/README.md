# torch-cryo-image-models

[![License](https://img.shields.io/pypi/l/torch-cryo-image-models.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/primitives/torch-cryo-image-models/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-cryo-image-models.svg?color=green)](https://pypi.org/project/torch-cryo-image-models)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-cryo-image-models.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Data models for cryo-EM and cryo-ET images, with their metadata and the
preprocessing applied to them: `Exposure`, the frames of one dose-fractionated
exposure, with the detector corrections applied before motion correction, and
`TiltSeries`, the alignment geometry of a tilt series, with the loading and
preprocessing of its images. Motion correction turns an exposure into a
micrograph, as reconstruction turns a tilt series into a tomogram.

## Installation

```bash
pip install torch-cryo-image-models
```

To load alignment data from AreTomo, ETOMO or Warp files, or raw tilt images via
`load_tilt_series_images()`, install the optional IO dependencies:

```bash
pip install torch-cryo-image-models[io]
```

## Exposures and detector corrections

- `Exposure`: the pixel spacing, dose per frame (one value or one per frame),
  pre-exposure and voltage of one exposure, with its `(t, h, w)` frames or, when
  they aren't loaded, just their number (`n_frames`) and the movie file
  (`frames_path`, never read by this package), and optionally their CTF (a
  `torch_ctf.CTF` at the image centre) and motion (`frame_shifts` per frame and a
  `local_shifts_2d` model), the counterparts of a `TiltSeries`' CTF and alignment.
  `frame_positions` places points of the aligned exposure on every frame.
- `orient_reference`: orient a gain or dark reference onto the frames.
- `orientation_from_motioncor`: the orientation for MotionCor2's `-RotGain` /
  `-FlipGain` and RELION's `--gain_rot` / `--gain_flip`.
- `find_reference_orientation`: rank the orientations of a gain by how well the
  raw frames match it.
- `subtract_dark`, `apply_gain`: apply an oriented dark or gain reference.
- `correct_defects`: replace the pixels of a boolean defect mask (a defect map, bad
  lines, a converted defect file) with the mean of their good neighbours, Poisson
  noise or zero.
- `find_hot_pixels`, `remove_hot_pixels`: pixels that stand out from their
  neighbourhood in the sum of the frames, as RIPPLE finds and replaces them.

The gain and dark conventions are those of
[MotionCor2](https://doi.org/10.1038/nmeth.4193) and
[RELION](https://doi.org/10.1107/S205225251801463X); the hot-pixel detection and
the defect fills come from [RIPPLE](https://github.com/Lucaslab-Berkeley/RIPPLE).

### Orientation

The detector corrections work on arrays and read no files. Frames are expected with row 0 at
the bottom, as IMOD displays them and as MotionCor2, RELION and RIPPLE read them
(TIFF frames flipped upside down, EER and MRC frames as stored). An EPU `.gain` is
a TIFF; used with EER frames, it is read without the TIFF flip, as RELION and RIPPLE
do.

A reference is oriented onto the frames by a 2 x 2 signed permutation matrix `M`
on `(y, x)` index vectors measured from the array centres:
`oriented[i] = reference[M @ i]`. There are 8 such matrices: the identity, the
flips along y and x, the transpose and their combinations. Take one from your
MotionCor2 or RELION settings, or let the frames pick it:

```python
orientation = orientation_from_motioncor(rotation=1, flip=1)

orientations, correlations = find_reference_orientation(raw_frames, gain)
orientation = orientations[0]  # if correlations[0] stands clearly above the rest
```

A defect mask has no orientation of its own: give it in the frames' orientation.

### Order of the corrections

The dark is subtracted before the gain is applied, `(raw - dark) * gain`, as in
MotionCor2 and RELION. Raw frames are integers: convert them to floating point
first. Hot pixels are found on the corrected frames.

```python
from torch_cryo_image_models import (
    Exposure,
    apply_gain,
    correct_defects,
    orient_reference,
    orientation_from_motioncor,
    remove_hot_pixels,
    subtract_dark,
)

exposure = Exposure(frames=frames.float(), pixel_spacing=1.07, dose_per_frame=0.43)
orientation = orientation_from_motioncor(rotation=3, flip=0)
dark = orient_reference(dark, orientation)
gain = orient_reference(gain, orientation)
frames = subtract_dark(exposure.frames, dark)
frames = apply_gain(frames, gain)
frames = correct_defects(frames, defects)
frames = remove_hot_pixels(frames)
```

## Tilt series

`TiltSeries` holds cryo-ET tilt series alignment geometry in PyTorch, and the
package loads and preprocesses the raw tilt images it describes:

* loading alignment metadata from AreTomo (`.aln`), ETOMO directories and Warp
  XML files using [`alnfile`](https://github.com/teamtomo/alnfile),
  [`etomofiles`](https://github.com/teamtomo/etomofiles) and `warpxmlfile`
* storing tilt series alignment parameters: one rigid body per tilt (tilt angle, tilt
  axis angle, x-tilt, translation, scale) and one per-series `stage2tomo` that places
  the reconstruction relative to the specimen (see the `TiltSeries` docstring for the
  spaces and gauge freedoms)
* `provenance`: every loader records the loader, the source file, the teamtomo package
  versions and, from a source checkout, the git commit
* computing projection matrices and projecting 3D points into 2D detector
  coordinates
* `load_tilt_series_images()`: loading the raw tilt images a `TiltSeries` points
  to (`image_path`/`image_indices`), via [`mrcfile`](https://github.com/ccpem/mrcfile)
* `normalize_on_central_crop()` / `subtract_plane()`: normalization and linear
  background subtraction building blocks
* `preprocess_tilt_series_images()`: a full per-image preprocessing pipeline -
  background plane subtraction, a bandpass filter (mirror-padded and soft-masked
  to suppress edge artifacts), and central-crop normalization

* per-tilt CTF parameters (`ts.ctf`, a [`torch_ctf.CTF`](../torch-ctf), loaded by
  `from_warp_xml`), the defocus of 3D points in every tilt
  (`calculate_defocus_at_points`) and 2D CTFs for the subtilts of 3D points
  (`calculate_ctf_at_points`, via [`torch-ctf`](../torch-ctf))
* `extract_particle_images()`: particles cut out of every tilt image, with the
  transfer function of each: the CTF at the particle's own height, dose and
  whitening. `whiten_tilt_images()` whitens the images for it
* `MovementGrid`: a smooth 2D movement of every tilt image, to use as `local_shifts_2d`

All 3D/2D positions are in `zyx`/`yx` coordinates, in Angstroms, relative to the
tomogram/detector center. Translations are stored in Angstroms as `(y, x)`.

### CTF

```python
from torch_cryo_image_models import (
    calculate_ctf_at_points,
    calculate_defocus_at_points,
    from_warp_xml,
)

ts = from_warp_xml("TS_01.xml")  # ts.ctf.defocus_um, ts.ctf.astigmatism_um, ... per tilt
defocus = calculate_defocus_at_points(ts, points_zyx)  # (n_points, n_tilts), micrometres
ctf = calculate_ctf_at_points(ts, points_zyx, image_shape=(64, 64), pixel_spacing=6.0)
# (n_points, n_tilts, 64, 33): rfft layout, DC at [0, 0]
```

Defocus and astigmatism are in micrometres (underfocus positive); astigmatism is
`(defocus_u - defocus_v) / 2`, its angle in degrees from x towards +y (rows), phase
shift in degrees. `ts.ctf.defocus_um[t]` is the defocus at microscope z = 0 (the height
of the stage origin: the tomogram centre, unless `stage2tomo` has a translation); a point at height z Angstroms, +z
towards the electron source, has defocus `ts.ctf.defocus_um[t] - 1e-4 * z`. The CTF
uses torch-ctf's sign: `-amplitude_contrast` at zero frequency, the negative of
RELION's. Dose weighting and higher-order aberrations are not included. See
[docs/ctf_conventions.md](docs/ctf_conventions.md).

A tilt series can also be built from the CTFs fitted to its exposures, each at its
image centre. Passing `exposures` (one `Exposure` per tilt, usually without frames) and
no `ctf` fills `ts.ctf` from them: an exposure's defocus becomes the defocus at
microscope z = 0 by adding `1e-4 * z`, with z the height of the point of the
tomogram's central plane at that tilt's image centre (`ts.image_centre_points()`).
Those points then have exactly the fitted defocus in `calculate_defocus_at_points`.

### Reconstruction

Subtilt/subvolume extraction and full volume reconstruction live in
[`torch-reconstruct-tomogram`](../../algorithms/torch-reconstruct-tomogram/README.md).
See the [`examples/`](examples/) folder for loading a tilt series from AreTomo
output.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file
for details.
