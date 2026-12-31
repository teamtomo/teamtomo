# torch-trace-filaments

Trace filaments in cryo-ET segmentations, joining fragments along the way.

```python
from torch_segment_tomogram import predict_probabilities
from torch_trace_filaments import correlate_cylinder, trace_filaments

probabilities = predict_probabilities(tomogram, pixel_spacing=10.0, feature="actin")
correlation, axis_index, axes = correlate_cylinder(
    probabilities,
    10.0,
    length=500,
    outer_radius=40,
    background_radius=70,
    min_std=0.02,
)
filaments = trace_filaments(
    correlation,
    axis_index,
    axes,
    10.0,
    min_seed=0.42,
    min_continuation=0.35,
    max_step=600,
    direction_coefficient=0.2,
    min_distance=80,
    min_length=700,
)
filaments[0].points  # (n, 3) zyx, voxels
```

1. `correlate_cylinder` finds the best cylinder orientation at every voxel.
2. `trace_filaments` follows it, from the strongest voxels outwards.

All lengths are in Å.

## Credits

This is an adaptation of [cyltrace](https://github.com/sjrothfuss/cyltrace)
(Harold) by Spencer J Rothfuss. The method is from Rigort *et al.* (2012) and
Weber *et al.* (2012), both J Struct Biol.

The package is BSD-3-Clause licensed. The MIT notice for the code adapted from
cyltrace is in [NOTICE](NOTICE).
