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

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file
for details.
