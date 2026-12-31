# ttts-template-matching

Find particles in a tilt series by matching a template at every position of the tomogram
and in many orientations.

The score is that of comparing the template's projections with every tilt image, each
through its own transfer function: the CTF at the particle's own position in that tilt,
dose and whitening. It is a signal-to-noise ratio, also near the edges, where only some
of the tilts see a particle.

```python
from torch_so3 import uniform_grid_with_max_error
from torch_cryo_image_models import whiten_tilt_images
from ttts_template_matching import match_template

whitened, filters = whiten_tilt_images(images)  # binned to about 15 Å per pixel
matches = match_template(
    whitened, tilt_series, template, uniform_grid_with_max_error(15),
    volume_shape, pixel_spacing, resolution=35, whitening=filters,
    angular_error=15,  # optional: that of the rotations above
    sample_mask=mask,  # optional: only search where there is sample
)
positions, rotations, scores = matches.find_particles(min_distance=200, n=1000)
```

Positions are in Angstroms from the tomogram centre, and rotations turn the template
into the tomogram, both zyx.

The tilt series needs its `ctf`, and `exposures` for the decay with dose. Erase gold beads
from the images first, for example with `torch-cryoeraser`: the score grows with density,
so a bead scores far higher than any particle.

## Choosing the options

- `angular_error` is the largest error of the grid of rotations. The template is averaged
  over the errors to expect, because detail that a coarse search turns out of place can
  only add noise. Whether that helps depends on the particle: with a grid of 15 degrees
  it found more ribosomes, but fewer ATP synthase dimers. Try both.
- `orientation_limit` restricts each position to rotations that point an axis of the
  template in a given direction, such as the normal of a membrane.
- `max_voxels` trades memory for speed.
- The change of the CTF with height hardly matters for a coarse search. It starts to at
  about 20 Å.

## How it is fast

- The images are filtered and backprojected once, and each rotation costs one
  correlation in 3D. The CTF is applied to the images, for several defocus values that
  each voxel interpolates between, so its change with height costs nothing per rotation.
- With a `sample_mask` the volume is divided in tiles that follow the sample, and only
  those are searched.
- A coarse search is enough: find candidates at low resolution and refine them.
