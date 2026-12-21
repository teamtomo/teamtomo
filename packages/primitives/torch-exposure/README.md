# torch-exposure

The frames of one dose-fractionated exposure and their metadata, and the detector
corrections applied to them before motion correction. Motion correction turns an
exposure into a micrograph, as reconstruction turns a tilt series into a tomogram.

- `Exposure`: `(t, h, w)` frames with their pixel spacing, dose per frame,
  pre-exposure and voltage.
- `orient_reference`: rotate, then flip, a gain or dark reference onto the frames
  (MotionCor2's `-RotGain` / `-FlipGain`, RELION's `--gain_rot` / `--gain_flip`).
- `apply_gain`, `subtract_dark`: apply an oriented gain or dark reference.
- `correct_defects`: replace the pixels of a boolean defect mask (a defect map, bad
  lines, a converted defect file) with the mean of their good neighbours, Poisson
  noise or zero.
- `find_hot_pixels`, `remove_hot_pixels`: pixels far from their frame's mean, as
  RIPPLE finds and replaces them.

Frames are indexed with row 0 at the bottom, as IMOD displays them: read TIFF frames
flipped upside down, as IMOD, MotionCor2, RELION and RIPPLE do.

```python
from torch_exposure import (
    Exposure,
    apply_gain,
    correct_defects,
    orient_reference,
    remove_hot_pixels,
)

exposure = Exposure(frames=frames, pixel_spacing=1.07, dose_per_frame=0.43)
gain = orient_reference(gain, rotation=3, flip=0)
frames = apply_gain(exposure.frames, gain)
frames = correct_defects(frames, defects)
frames = remove_hot_pixels(frames)
```
