# ttts-membrane-subtraction

*Work in progress.* Model membranes in 3D and subtract their projections from
cryo-ET tilt images. A 3D analogue of
[torch-subtract-membranes-2d](https://github.com/teamtomo/torch-subtract-membranes-2d).
Projection, fitting and subtraction come from
[ttts-signal-subtraction](../ttts-signal-subtraction).

```python
from ttts_membrane_subtraction import model_membranes, subtract_membranes

# images: (t, h, w) preprocessed tilt images, tilt_series: TiltSeries
# tomogram: (d, h, w) reconstructed from them, probabilities: membrane segmentation
model = model_membranes(tilt_series, images, tomogram, probabilities, pixel_spacing=10.0)
subtracted, membranes, transfer = subtract_membranes(tilt_series, images, model, 10.0)
```

Work at about 10 Å/px. On the one tilt series tested so far, modelling at 5 Å/px
removed about the same membrane density up to 30 Å resolution and took about
four times longer.

## Method

1. **Geometry** (`membrane_geometry`). Smooth the membrane probabilities with a
   Gaussian. A thin slab becomes a ridge whose log is close to a parabola
   along the normal. So the eigenvector of the Hessian of log p with the most
   negative eigenvalue is the normal n, and one Newton step gives each voxel's
   signed offset s from the midsurface. This needs no skeletonisation and no
   nearest-neighbour search. Voxels with |s| up to `band_halfwidth` form the
   band. Each connected component of the mask is one membrane.
   The Hessian gives n only up to sign, so the normals are then oriented
   consistently along each membrane (`orient_normals`): the sign is propagated
   over a minimum spanning tree of neighbouring band voxels, weighted by
   1 - |n_i . n_j| (Hoppe et al., 1992). Each piece is then flipped to point
   outward from its centroid, which is outward for closed membranes.
2. **Model** (`MembraneModel`). density(x) = amplitude(x) *
   profile_c(s(x) - n(x) . u(x)). The model has three parts:
   - profile_c: one signed 1D profile per membrane, so an asymmetric bilayer
     is modelled (`signed=False` gives an unsigned profile of |s - n . u|).
   - u: a smooth midsurface displacement (cubic B-spline grid).
   - amplitude: a smooth scale (cubic B-spline grid).

   Profiles start as the tomogram density binned by distance.
3. **Projection** (`project_voxels` in ttts-signal-subtraction). Each band voxel is splatted bilinearly
   into each tilt, using the global alignment of the `TiltSeries`.
4. **Fit in tilt space** (`model_membranes`, with `refine_model`). Adam on profiles, displacement
   and amplitude. Each step projects into a few random tilts, fits a per-tilt,
   per-shell transfer T(|k|) = Re(sum I P*) / sum |P|^2 in closed form, and
   minimises |I - T P|^2 up to `resolution` (20 Å by default; the
   subtraction is low-passed the same way). T absorbs CTF, dose filtering
   and scale. Fitting in
   tilt space avoids the missing-wedge bias of profiles measured in the
   tomogram.
5. **Subtract** (`subtract_membranes`, with `subtract_model`). Project, fit T per tilt, subtract.

## Limitations

- Normal orientation is only outward for closed membranes; for open sheets
  it is consistent along the sheet but its direction is arbitrary.
- Global alignment only: the local shifts of a `TiltSeries` are ignored.
- Membranes closer together than about twice `sigma` are merged by the
  smoothing.
- The membranes come from the segmentation: any membrane it misses stays in
  the images.
