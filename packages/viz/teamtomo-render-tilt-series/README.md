# teamtomo-render-tilt-series

Draws particles as they lie in the images of a tilt series, with
[teamtomo-render-map](../teamtomo-render-map).

## All particles over the images

```python
from teamtomo_render_map import marching_cubes, soft_light
from teamtomo_render_tilt_series import render_tilt_series

surface = marching_cubes(volume, level=0.02)
frames = render_tilt_series(
    images,  # (t, h, w)
    surface,
    soft_light(surface),
    positions,  # (n, 3) zyx, in Angstroms from the tomogram's centre
    rotations,  # (n, 3, 3), from the map to the tomogram
    tilt_series.projection_matrices @ tilt_series.tomo2sample,  # torch_tilt_series
    tilt_series.tilt_axis_angle,
    pixel_spacing=pixel_spacing,  # of the images
    voxel_spacing=voxel_spacing,  # of the map
    shifts=shifts,  # (n, t, 2) yx from refinement, in Angstroms, optional
    color=(1.0, 0.78, 0.4),
)
for image, particles in frames:  # (h, w) and (h, w, 4) RGB and opacity
    ...
```

The sample turns smoothly from frame to frame: the shifts are taken out of the images, the
tilt axis runs along y whatever its angle on the detector, and the middle depth of the
particles stays in the middle. `align_tilt_images` does this for images alone, and returns
the projection matrices that go with them.

## One particle in every image

`render_tilt_images` draws one particle in each tilt, at the scale of the images and
centred like a crop of the original images around it, on pixel `size // 2`:

```python
from teamtomo_render_tilt_series import render_tilt_images

pictures = render_tilt_images(
    surface,
    soft_light(surface),
    tilt_series.projection_matrices @ tilt_series.tomo2sample,
    rotation=rotation,  # 3x3, from the map to the tomogram
    size=256,  # side of the crops, in pixels
    scale=voxel_spacing / pixel_spacing,
)  # (t, 256, 256, 3)
```

Show images and pictures with row 0 at the top. A tilt image does not tell the front of a
particle from its back: the pictures show the side with the smaller z.
