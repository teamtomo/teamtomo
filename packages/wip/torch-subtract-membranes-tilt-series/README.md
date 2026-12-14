# torch-subtract-membranes-tilt-series

*Work in progress.* Model membranes in 3D and subtract their projections from
cryo-ET tilt images. A 3D analogue of
[torch-subtract-membranes-2d](https://github.com/teamtomo/torch-subtract-membranes-2d).

```python
from torch_subtract_membranes_tilt_series import model_membranes, subtract_membranes

# images: (t, h, w) preprocessed tilt images, tilt_series: TiltSeries
# tomogram: (d, h, w) reconstructed from them, probabilities: membrane segmentation
model = model_membranes(tilt_series, images, tomogram, probabilities, pixel_spacing=10.0)
subtracted, membranes, transfer = subtract_membranes(tilt_series, images, model, 10.0)
```

## Method

1. **Geometry** (`membrane_geometry`). Smooth the membrane probabilities with a
   Gaussian. A thin slab becomes a ridge whose log is close to a parabola
   along the normal. So the eigenvector of the Hessian of log p with the most
   negative eigenvalue is the normal n, and one Newton step gives each voxel's
   signed offset s from the midsurface. This needs no skeletonisation and no
   nearest-neighbour search. Voxels with |s| up to `band_halfwidth` form the
   band. Each connected component of the mask is one membrane.
2. **Model** (`MembraneModel`). density(x) = amplitude(x) *
   profile_c(|s(x) - n(x) . u(x)|). The model has three parts:
   - profile_c: one unsigned 1D profile per membrane.
   - u: a smooth midsurface displacement (cubic B-spline grid).
   - amplitude: a smooth scale (cubic B-spline grid).

   Profiles start as the tomogram density binned by distance.
3. **Projection** (`project_voxels`). Each band voxel is splatted bilinearly
   into each tilt, using the global alignment of the `TiltSeries`.
4. **Fit in tilt space** (`model_membranes`). Adam on profiles, displacement
   and amplitude. Each step projects into a few random tilts, fits a per-tilt,
   per-shell transfer T(|k|) = Re(sum I P*) / sum |P|^2 in closed form, and
   minimises |I - T P|^2. T absorbs CTF, dose filtering and scale. Fitting in
   tilt space avoids the missing-wedge bias of profiles measured in the
   tomogram.
5. **Subtract** (`subtract_membranes`). Project, fit T per tilt, subtract.

## Limitations

- Unsigned profiles: the bilayer is treated as symmetric.
- Global alignment only: the local shifts of a `TiltSeries` are ignored.
- Membranes closer together than about twice `sigma` are merged by the
  smoothing.
- The membranes come from the segmentation: any membrane it misses stays in
  the images.
