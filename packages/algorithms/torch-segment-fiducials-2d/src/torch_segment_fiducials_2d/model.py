"""Deprecated: the network now lives in `torch-segment-micrograph`."""

import warnings

from torch_segment_micrograph._fiducial import get_latest_checkpoint
from torch_segment_micrograph._unet import ResidualUNet18

__all__ = ["ResidualUNet18", "get_latest_checkpoint"]

warnings.warn(
    "torch_segment_fiducials_2d.model is deprecated; use torch-segment-micrograph, "
    "e.g. torch_segment_micrograph.predict_probabilities(image, pixel_spacing, "
    "'fiducial').",
    DeprecationWarning,
    stacklevel=2,
)
