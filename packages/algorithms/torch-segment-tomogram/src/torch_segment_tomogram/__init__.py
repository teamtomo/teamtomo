"""Segment features in cryo-ET tomograms with the best available pretrained network.

Each feature is segmented by one network, chosen by hand; see
`list_features` for which network segments which feature and what to
cite.

The networks, their training and their weights are the work of the easymode
authors (https://github.com/mgflast/easymode; So-Last et al. 2026, bioRxiv
10.64898/2026.05.19.726344). The sv2 networks were trained with and are run as
by Ais (Last et al. 2024, eLife). This package reimplements the networks and
inference schemes in PyTorch and fetches the published weights at runtime.

The membrane-complex features (flagellar motor, type IV pilus machine, type IV
secretion system) are the exception: their networks are by Owens, Hart, Morse
and Jensen, and their probabilities peak at the centre of each complex.
`membrane_normals` aligns such peaks to the membrane.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-segment-tomogram")
except PackageNotFoundError:
    __version__ = "uninstalled"

from torch_segment_tomogram._features import FeatureInfo
from torch_segment_tomogram._membrane import membrane_normals, relion_euler_angles
from torch_segment_tomogram._predict import (
    list_features,
    predict_mask,
    predict_probabilities,
)

__all__ = [
    "FeatureInfo",
    "list_features",
    "membrane_normals",
    "predict_mask",
    "predict_probabilities",
    "relion_euler_angles",
]
