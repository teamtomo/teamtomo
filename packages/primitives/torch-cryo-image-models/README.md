# torch-cryo-image-models

Data models for cryo-EM and cryo-ET images, with their metadata and the
preprocessing applied to them. It holds `Exposure`, the frames of one
dose-fractionated exposure, and the detector corrections applied to them before
motion correction. Motion correction turns an exposure into a micrograph, as
reconstruction turns a tilt series into a tomogram.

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

## Orientation

This package works on arrays and reads no files. Frames are expected with row 0 at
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

## Order of the corrections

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
