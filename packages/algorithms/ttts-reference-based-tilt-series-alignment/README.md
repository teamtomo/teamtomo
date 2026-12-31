# ttts-reference-based-tilt-series-alignment

Refine the alignment of a tilt series on the particles in it, by comparing their images
with those predicted from a reference. Takes a `TiltSeries` and returns a refined copy.

`refine_image_movement` fits a smooth movement of every tilt image, such as a 3×3 grid,
to all the particles that the image holds. The movement belongs to the image: no
particle has a shift of its own. It becomes the `local_shifts_2d` of the tilt series, so
everything that projects points uses it.

```python
from ttts_refine_particle_poses import predict_images
from ttts_reference_based_tilt_series_alignment import (
    refine_image_movement,
    score_image_shifts,
)

predicted = predict_images(images, reference, rotations[:, None])[:, 0]
scores = score_image_shifts(images, predicted, tilt_scale)
refined = refine_image_movement(
    tilt_series, positions, scores, image_shape=(h * pixel_spacing, w * pixel_spacing)
)
```

The images can be predicted by any means. For half-maps, refine one copy of the tilt
series for each half-set, on its own particles and reference.
