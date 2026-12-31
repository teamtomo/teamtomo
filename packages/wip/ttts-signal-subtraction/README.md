# ttts-signal-subtraction

*Work in progress.* Shared steps for subtracting a 3D density model from
cryo-ET tilt images: project the model into each tilt, fit it per tilt and
subtract it. Feature packages such as
[ttts-membrane-subtraction](../ttts-membrane-subtraction) build the model.

```python
from ttts_signal_subtraction import refine_model, subtract_model

# model(): (n,) density at voxels (n, 3), in a volume of volume_shape
refine_model(model, voxels, volume_shape, tilt_series, images, 10.0, param_groups)
subtracted, fitted, transfer = subtract_model(
    model(), voxels, volume_shape, tilt_series, images, 10.0
)
```

- **Projection** (`voxel_projection_matrices`, `project_voxels`). Each voxel
  is splatted bilinearly into each tilt, using the global alignment of the
  `TiltSeries`. The volume is centred on the rotation centre.
- **Transfer** (`fit_transfer`, `apply_transfer`, `radial_shells`). A
  per-tilt, per-shell T(|k|) = Re(sum I P*) / sum |P|^2, fitted in closed
  form. T absorbs CTF, dose filtering and scale, so the model only has to
  describe the shape of the density.
- **Refinement** (`refine_model`). Adam on the model's parameters. Each step
  projects into a few random tilts, fits T and minimises the relative
  residual |I - T P|^2 up to `resolution` (`lowpass_filter`). Fitting in
  tilt space avoids the missing-wedge bias of the tomogram.
- **Subtraction** (`subtract_model`). Project, fit T per tilt, low-pass and
  subtract.

Global alignment only: the local shifts of a `TiltSeries` are ignored.
