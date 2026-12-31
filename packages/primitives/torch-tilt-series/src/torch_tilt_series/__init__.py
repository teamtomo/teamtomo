"""Deprecated: torch-tilt-series moved to torch-cryo-image-models.

Every name, and the ``ctf``, ``io``, ``preprocessing``, ``provenance``,
``tilt_series`` and ``utils`` submodules, are those of ``torch_cryo_image_models``,
so existing imports keep working until they are switched over.
"""

import sys
import warnings
from importlib.metadata import PackageNotFoundError, version

import torch_cryo_image_models
from torch_cryo_image_models import (
    TiltSeries,
    calculate_ctf_at_points,
    calculate_defocus_at_points,
    calculate_defocus_gradient,
    from_aretomo_output,
    from_etomo_directory,
    from_warp_xml,
    load_tilt_series_images,
    loader_provenance,
    normalize_on_central_crop,
    preprocess_tilt_series_images,
    subtract_plane,
)

try:
    __version__ = version("torch-tilt-series")
except PackageNotFoundError:
    __version__ = "uninstalled"

warnings.warn(
    "torch-tilt-series moved to torch-cryo-image-models: import from "
    "torch_cryo_image_models instead of torch_tilt_series",
    DeprecationWarning,
    stacklevel=2,
)

# `import torch_tilt_series.io` finds the moved module here, so code written
# against the old layout gets the very same objects.
for _name in ("ctf", "io", "preprocessing", "provenance", "tilt_series", "utils"):
    _module = getattr(torch_cryo_image_models, _name)
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module

__all__ = [
    "TiltSeries",
    "calculate_ctf_at_points",
    "calculate_defocus_at_points",
    "calculate_defocus_gradient",
    "from_aretomo_output",
    "from_etomo_directory",
    "from_warp_xml",
    "load_tilt_series_images",
    "loader_provenance",
    "normalize_on_central_crop",
    "preprocess_tilt_series_images",
    "subtract_plane",
]
