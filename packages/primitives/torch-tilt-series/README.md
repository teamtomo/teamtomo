# torch-tilt-series

**Deprecated:** `torch-tilt-series` moved to
[`torch-cryo-image-models`](../torch-cryo-image-models/README.md). This package
only re-exports it, with a `DeprecationWarning` on import, so existing code keeps
working until it is switched over:

```python
# before
from torch_tilt_series import TiltSeries
# after
from torch_cryo_image_models import TiltSeries
```

Install `torch-cryo-image-models` (or `torch-cryo-image-models[io]` for the file
loaders) instead.

## Changes since 0.7.0

- `TiltSeries.ctf` holds per-tilt CTF parameters as a `torch_ctf.CTF`, which
  `from_warp_xml` loads, and `calculate_defocus_at_points` /
  `calculate_ctf_at_points` give the defocus and 2D CTF of 3D points in every
  tilt.
- `from_warp_xml` absorbs `AreAnglesInverted="True"` into the geometry, with a
  warning: `tilt_angles` and `x_tilts` are the negatives of Warp's `Angles` and
  `LevelAngleX`, and `levelled2tomo` is the identity instead of a z flip.
  Points project to the same image positions as before, but code that reads
  the tilt angles of such XMLs sees the opposite sign.
- `from_warp_xml` reads the image size from the header of `image_path` when the
  XML has no `ImageDimensionsAngstrom`.
- `TiltSeries` takes the `exposures` of its tilts
  (`torch_cryo_image_models.Exposure`, usually without frames). Without a
  `ctf`, the per-tilt CTF comes from the exposures' CTFs
  (`ctf_from_exposures`): each is fitted at its image centre, so its defocus is
  moved to microscope z = 0 using the height of `image_centre_points`.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file
for details.
