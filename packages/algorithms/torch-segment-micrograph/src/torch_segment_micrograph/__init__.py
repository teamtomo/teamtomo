"""Segment features in cryo-EM micrographs and tilt images."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-segment-micrograph")
except PackageNotFoundError:
    __version__ = "uninstalled"

from torch_segment_micrograph._features import FeatureInfo
from torch_segment_micrograph._predict import (
    list_features,
    predict_mask,
    predict_probabilities,
)

__all__ = [
    "FeatureInfo",
    "list_features",
    "predict_mask",
    "predict_probabilities",
]
