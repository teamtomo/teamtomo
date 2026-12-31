# ttts-refine-particle-poses

Search and refine the poses of particles against a reference, using the images of a
tilt series rather than subtomograms. Every image is compared through its own transfer
function: the CTF at the particle's height, dose and whitening.

Each step takes the images of some particles, a reference, their current rotations and
the signal scale of each tilt, and returns `Poses`. Run any of them, in any order:

- `search_poses_global`: every orientation of a grid.
- `search_poses_branch_and_bound`: every orientation, skipping those that cannot be the
  best, after Punjani et al. (2017).
- `search_poses_local`: small rotations of the current pose. Pass the rotations through
  `relax_symmetry` to try the symmetry-related poses too.
- `search_poses_multistart`: every orientation, by climbing from many starts at once at
  low resolution and going on with the best of them.
- `refine_poses_gradient`: continuous, from a pose that is already close.

## Which search to use

For particles of unknown orientation, how finely the orientations are tried matters more
than how. On 60 ribosomes of one EMPIAR-10499 tilt series, cutting the number of tilts to
make them harder, on an M4 Pro GPU:

| search | time per particle | right with 8 tilts | right with 4 tilts |
| --- | --- | --- | --- |
| `search_poses_global`, 15° at 28 Å, then local | 0.13 s | 42 | 15 |
| `search_poses_global`, 10° at 28 Å, then local | 0.44 s | 47 | 26 |
| `search_poses_multistart`, 340 starts | 0.75 s | 51 | 29 |
| `search_poses_global`, 7.5° at 20 Å, then local | 1.7 s | 55 | 30 |
| `search_poses_branch_and_bound` | 2.7 s | 56 | 36 |

With all tilts even a 15° grid at 40 Å found all 60. So start with a coarse grid, go to
`search_poses_multistart` when the signal is weak, and to `search_poses_branch_and_bound`
when a missed orientation costs more than time.

## Example

Offsets are searched along each particle's own axes, with a range for each axis.

```python
from torch_cryo_image_models import extract_particle_images, whiten_tilt_images
from ttts_refine_particle_poses import (
    local_rotations,
    offset_grid,
    prepare_reference,
    refine_poses_gradient,
    search_poses_local,
    tilt_scale_terms,
)

whitened, filters = whiten_tilt_images(images)
reference = prepare_reference(volume)


def extract(positions):
    return extract_particle_images(
        whitened, tilt_series, positions, box, resolution, pixel_spacing, filters
    )


cross, power = tilt_scale_terms(extract(positions), reference, rotations)
scale = (cross.sum(0) / power.sum(0)).clamp(min=0)

poses = search_poses_local(
    extract(positions), reference, rotations, scale,
    local_rotations(radius=6, step=3), offset_grid(radius=10, step=5),
)
positions, rotations = positions + poses.offsets, poses.rotations
poses = refine_poses_gradient(extract(positions), reference, rotations, scale)
```

The images of many particles take a lot of memory: loop over batches of them. For
half-maps, run the steps on each half-set with its own reference.

On a GPU the scoring runs as Mojo kernels, and elsewhere as torch.
