# ttts-particle-averaging

Average particles straight from the images of a tilt series, without subtomograms. Every
image is weighted by its own squared transfer function (CTF at the particle's height,
dose, whitening and signal scale), which makes the average the least-squares solution.

```python
from torch_cryo_image_models import extract_particle_images
from ttts_particle_averaging import ParticleAverage

average = ParticleAverage(box, device)
for positions, rotations in batches:
    images = extract_particle_images(
        whitened, tilt_series, positions, box, 2 * pixel_spacing, pixel_spacing,
        filters, low_resolution=1e9,
    )
    average.insert(images, rotations, tilt_scale)
volume = average.solve()
```

For half-maps, make one average for each half-set, then pass their FSC to `solve` for a
Wiener-filtered map.
