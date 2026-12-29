# ttts-particle-classification-3d

Sort the particles of tilt series into 3D classes. Every particle is compared with all
class maps in its own tilt images, with the CTF, dose weighting and noise of each tilt,
so the missing wedge does not drive the classes. Poses are fixed, or refined for every
particle in every class.

```python
import torch
from torch_cryo_image_models import extract_particle_images
from ttts_particle_classification_3d import (
    ParticleBatch,
    classify_particles,
    random_responsibilities,
)

batches, count = [], 0
for series, (whitened, tilt_series, positions, rotations, tilt_scale) in enumerate(data):
    images = extract_particle_images(
        whitened, tilt_series, positions, box, resolution, pixel_spacing, filters
    )
    index = torch.arange(count, count + len(positions))
    batches.append(ParticleBatch(images, rotations, tilt_scale, index, series))
    count += len(positions)

start = random_responsibilities(count, 4, torch.Generator().manual_seed(0))
result = classify_particles(batches, start, solvent_mask)
result.classes, result.maps, result.class_weights
```

- Use a solvent mask that follows the shape of the particle. A loose sphere adds
  unknowns, and random starts then fail sooner when the signal is weak.
- Run a few random starts and keep the one with the highest log-likelihood.
- `focus_mask` limits where the classes may differ.
- To refine poses, start from the responsibilities of a run with fixed poses and pass
  `pose_searches`, coarse to fine.
