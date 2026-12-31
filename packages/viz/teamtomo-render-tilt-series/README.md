# teamtomo-render-tilt-series

Draws particles as they lie in the images of a tilt series, with
[teamtomo-render-map](../teamtomo-render-map).

## A tilt series, with or without alignment and particles

```python
from teamtomo_render_map import marching_cubes, soft_light
from teamtomo_render_tilt_series import Particles, render_tilt_series

surface = marching_cubes(volume, level=0.02)
particles = Particles(
    surface,
    soft_light(surface),
    voxel_spacing,
    positions,  # (n, 3) zyx, in Angstroms from the tomogram's centre
    rotations,  # (n, 3, 3), from the map to the tomogram
    shifts,  # (n, t, 2) yx from refinement, in Angstroms, optional
)
matrices = tilt_series.projection_matrices @ tilt_series.tomo2stage  # torch_cryo_image_models
angle = tilt_series.tilt_axis_angle

frames = render_tilt_series(images, matrices, pixel_spacing, angle, particles)
frames = render_tilt_series(images, matrices, pixel_spacing, angle)  # only the images
frames = render_tilt_series(  # as recorded
    images, matrices, pixel_spacing, particles=particles, align=False
)
for frame in frames:  # (h, w, 3) RGB
    ...
```

Aligned, the sample turns smoothly from frame to frame: the shifts are taken out of the
images, the tilt axis runs along y whatever its angle on the detector, and the middle
depth of the particles stays in the middle.

## The parts

Each step also works alone. Here the particles are half transparent:

```python
from dataclasses import replace

from teamtomo_render_tilt_series import align_tilt_images, lay_over, render_particles

images, matrices, shifts = align_tilt_images(
    images, matrices, angle, pixel_spacing, shifts=particles.shifts
)
particles = replace(particles, shifts=shifts)
pictures = render_particles(particles, matrices, images.shape[-2:], pixel_spacing)
for image, picture in zip(images, pictures):  # (h, w) and (h, w, 4), with opacity
    picture[..., 3] *= 0.5
    frame = lay_over(image, picture)
```

Leave out `align_tilt_images` to draw over the images as recorded.

## The tomogram

`project_tomogram` looks through the tomogram along the views of the tilt series and
draws the darkest density on every line of sight, a minimum intensity projection. With
the matrices of the images, its pictures lie exactly over them:

```python
from teamtomo_render_tilt_series import project_tomogram, smooth_tomogram

smooth = smooth_tomogram(tomogram, sigma=20, voxel_spacing=voxel_spacing)
pictures = project_tomogram(
    smooth, matrices, images.shape[-2:], voxel_spacing, pixel_spacing, average=300
)
```

The minimum of many noisy voxels is mostly noise. A blur helps, and so does `average`, a
running average along the line of sight before the minimum is taken: 300 Å brings out
membranes that are seen edge-on. Use `mode="max"` if density is light on dark.

## One particle in every image

`render_tilt_images` draws one particle in each tilt, at the scale of the images and
centred like a crop of the original images around it, on pixel `size // 2`:

```python
from teamtomo_render_tilt_series import render_tilt_images

pictures = render_tilt_images(
    surface,
    soft_light(surface),
    tilt_series.projection_matrices @ tilt_series.tomo2stage,
    rotation=rotation,  # 3x3, from the map to the tomogram
    size=256,  # side of the crops, in pixels
    scale=voxel_spacing / pixel_spacing,
)  # (t, 256, 256, 3)
```

Show images and pictures with row 0 at the top. A tilt image does not tell the front of a
particle from its back: the pictures show the side with the smaller z.
