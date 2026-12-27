# teamtomo-render-map

Fast pictures of cryo-EM maps: a white surface with soft light and black outlines.

```python
import torch
from teamtomo_render_map import render_map

volume = ...  # (d, h, w) torch tensor, ideally on a GPU
image = render_map(volume, level=0.02, dust=20)  # (1000, 1000, 3) RGB, 0 to 1
```

For several pictures of one map, compute the surface and its light once:

```python
from teamtomo_render_map import marching_cubes, remove_dust, render_surface, soft_light

surface = remove_dust(marching_cubes(volume, level=0.02), size=20)
light = soft_light(surface)
images = [render_surface(surface, light, rotation) for rotation in rotations]
```

`rotation` is a 3x3 matrix that acts on zyx column vectors. The view is along z, with x
to the right, y down and z away from the viewer. `render_surface` also takes a colour per
vertex.

### Next to a tilt image

`render_tilt_images` draws a particle as it lies in every image of a tilt series, at the
scale of the images and centred like a crop around the particle:

```python
from teamtomo_render_map import marching_cubes, render_tilt_images, soft_light

surface = marching_cubes(volume, level=0.02)
images = render_tilt_images(
    surface,
    soft_light(surface),
    tilt_series.projection_matrices @ tilt_series.tomo2sample,  # torch_tilt_series
    rotation=particle_rotation,  # 3x3, from the map to the tomogram
    size=256,  # side of the crops, in pixels
    scale=voxel_spacing / pixel_spacing,  # of the map and of the tilt images
)  # (n_tilts, 256, 256, 3)
```

The map's centre is voxel `n // 2` and lands on pixel `size // 2`, as in the rest of
TeamTomo. Show the crop and the picture with row 0 at the top. For one image, pass
`scale` and `rotation=projection[:3, :3] @ particle_rotation` to `render_map`: the same
matrix gives the matching projection from `torch_fourier_slice.project_3d_to_2d`.

A tilt image does not tell the front of a particle from its back. The picture shows the
side with the smaller z.

## How it works

- **Surface**: marching cubes in two passes with one GPU thread per row of voxels, after
  the flying edges algorithm (Schroeder, Maynard and Geveci, 2015). The first pass counts
  vertices and triangles, the second writes them. Vertices are shared and the surface is
  closed.
- **Soft light**: light comes evenly from 64 directions, and a coarse depth map from each
  one says which vertices it reaches. The idea, the number of directions and the depth map
  size follow the soft lighting of [UCSF ChimeraX](https://www.rbvi.ucsf.edu/chimerax/).
  The light is computed per vertex, not per pixel, so it can be reused between views.
- **Outlines**: pixels near something closer to the viewer by more than 3% of the
  surface's depth are black, also as in ChimeraX.

No ChimeraX code is used. The kernels are written in Mojo and run on NVIDIA and Apple
GPUs; elsewhere a slower pure-torch version gives the same result.
