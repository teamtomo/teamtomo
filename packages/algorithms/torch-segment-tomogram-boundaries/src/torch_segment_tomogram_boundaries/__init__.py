"""Find the sample slab (lamella or cell) in a cryo-ET tomogram.

Two methods:

- :func:`predict_slab_probabilities` / :func:`predict_slab_mask` run the 2D U-Net
  of Pranav N. M. Shah's torch-segment-tomogram-boundaries (formerly
  torch-tomo-slab) on XZ and YZ sections, with its released weights. The network
  is reimplemented in plain PyTorch; MONAI and Lightning are not needed.
- :func:`find_sample_z_range` needs no network: it returns the z-range where the
  tomogram has visible structure.

:func:`fit_slab_planes` fits top and bottom planes to a slab mask;
:func:`mask_from_planes` and :func:`slab_thickness` use them.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-segment-tomogram-boundaries")
except PackageNotFoundError:
    __version__ = "uninstalled"

from torch_segment_tomogram_boundaries._planes import (
    SlabPlanes,
    fit_slab_planes,
    mask_from_planes,
    slab_thickness,
)
from torch_segment_tomogram_boundaries._predict import (
    predict_slab_mask,
    predict_slab_probabilities,
)
from torch_segment_tomogram_boundaries._unet import SlabUNet
from torch_segment_tomogram_boundaries._visible import find_sample_z_range
from torch_segment_tomogram_boundaries._weights import fetch_checkpoint, load_slab_unet

__all__ = [
    "SlabPlanes",
    "SlabUNet",
    "fetch_checkpoint",
    "find_sample_z_range",
    "fit_slab_planes",
    "load_slab_unet",
    "mask_from_planes",
    "predict_slab_mask",
    "predict_slab_probabilities",
    "slab_thickness",
]
