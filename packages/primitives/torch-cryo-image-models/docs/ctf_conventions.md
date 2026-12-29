# CTF conventions in torch-cryo-image-models

A `TiltSeries` carries its CTF parameters as `ts.ctf`, a `torch_ctf.CTF`
with per-tilt fields, and `calculate_defocus_at_points` /
`calculate_ctf_at_points` give the defocus and the 2D CTF of any 3D point in
every tilt. The CTF itself is rendered by torch-ctf (`calculate_ctf_2d`), so
the parameters follow torch-ctf's conventions; the field names below are
those of `CTF`.

## Conventions

1. **Defocus and astigmatism in micrometres**, as in torch-ctf. The geometry
   stays in Angstroms; heights are converted with `1e-4`.
2. **Underfocus is positive.**
3. **Astigmatism as mean and half difference.** `defocus_um` is
   `(defocus_u + defocus_v) / 2` and `astigmatism_um` is
   `(defocus_u - defocus_v) / 2`. Astigmatism may be negative, which is the
   same as the positive value with the angle turned by 90 degrees.
4. **Astigmatism angle in the detector (image array) frame.**
   `astigmatism_angle_degrees`, the
   direction of `defocus_u`: 0 along x (the last array axis, columns),
   positive angles turn towards +y (the row axis, increasing row index). It is
   defined on array axes rather than as "counter-clockwise", which depends on
   whether y is drawn up or down. It is fixed to the detector and does not
   rotate with `tilt_axis_angle`. For non-square images it is the physical
   angle.
5. **CTF sign: torch-ctf's.** `sin(chi)`: `-amplitude_contrast` at zero
   frequency, dark particles at underfocus, as in the raw images (the
   negative of RELION's CTF).
6. **Units of the other parameters.** `phase_shift_degrees` in degrees,
   `voltage_kev` in kV, `spherical_aberration_mm` in mm,
   `amplitude_contrast_fraction` as a fraction. `envelope_B` is not applied.
7. **Defocus of a point.** `defocus_um[t]` is the defocus of tilt `t` at
   microscope z = 0, the height of the stage origin: the tomogram centre, unless
   `stage2tomo` has a translation.
   For a point `p` in tomogram space, `z = TiltSeries.scope_z(p)` is its
   height in microscope space after `tomo2stage`, `local_shifts` and
   `stage2scope` (Angstroms, +z towards the electron source), and

   `defocus(p, t) = defocus_um[t] - 1e-4 * z` (micrometres):

   points further down the column are further underfocus.
8. **No handedness flag.** The hand of the geometry (the signs of the tilt
   angles and the tomogram axes) decides the sign of the defocus gradient. A
   reader for a format that stores the hand separately folds it into the
   geometry when loading, and warns that it has done so.
9. **The parameters are one `torch_ctf.CTF` on the `TiltSeries`**, `ts.ctf`,
   or `None` when unknown. Each field is a scalar, shared by all tilts, or
   one value per tilt, shape `(n_tilts,)`; other shapes are rejected.
   The `TiltSeries` moves the CTF to its device, and `copy()` and `to()`
   carry it. There is no CTF pixel size on the `TiltSeries`: the pixel
   spacing of the images to render is an argument of
   `calculate_ctf_at_points`.
10. **Plain per-tilt values.** Spatially varying CTF parameters within a tilt
    are not modelled beyond the height dependence of the defocus.
11. **Not modelled:** dose weighting and B-factors, `cos(tilt)` and other
    weights (a separate weighting step), odd aberrations (beam tilt, odd
    Zernike terms), even Zernike terms, anisotropic magnification, pixel-size
    anisotropy, and sample thickness. Readers ignore these when a file
    contains them.

## API

```python
import torch
from torch_ctf import CTF
from torch_cryo_image_models import (
    calculate_ctf_at_points,
    calculate_defocus_at_points,
)

ts.ctf = CTF(  # or load a TiltSeries with its CTF, e.g. from_warp_xml
    defocus_um=torch.tensor([3.0, 3.1, 3.2]),  # one value per tilt
    voltage_kev=torch.tensor(300.0),  # scalars are shared by all tilts
    spherical_aberration_mm=torch.tensor(2.7),
    amplitude_contrast_fraction=torch.tensor(0.07),
    phase_shift_degrees=torch.tensor(0.0),
)  # checked against the number of tilts, moved to the TiltSeries' device
defocus = calculate_defocus_at_points(ts, points_zyx)  # (n_points, n_tilts), um
ctf = calculate_ctf_at_points(ts, points_zyx, (64, 64), pixel_spacing=6.0)
# (n_points, n_tilts, 64, 33): rfft layout, DC at [0, 0], torch-ctf sign
z = ts.scope_z(points_zyx)  # (n_points, n_tilts), Angstroms, +z to the source
```

`points_zyx` are tomogram-space positions in Angstroms relative to the
tomogram centre, as for `project_points`. Everything is differentiable with
respect to the points, the geometry and every tensor of `ts.ctf`.
