"""Score tilt-series misalignment in cryo-ET tomograms.

A PyTorch port of the misalignment scorer from easymode
(https://github.com/mgflast/easymode): MissAlignment's patch-scoring network
(https://github.com/warpem/miss-alignment) with weights pretrained by Mart
So-Last on the easymode training collection. See :data:`CREDITS` for what to cite.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-estimate-tomogram-misalignment")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from torch_estimate_tomogram_misalignment._credits import CREDITS, Credits
from torch_estimate_tomogram_misalignment.estimate import (
    PatchMisalignmentEstimate,
    TomogramMisalignmentEstimate,
    estimate_patch_misalignment,
    estimate_tomogram_misalignment,
    load_pretrained_model,
    score_patches,
)
from torch_estimate_tomogram_misalignment.model import MisalignmentScorer

__all__ = [
    "CREDITS",
    "Credits",
    "MisalignmentScorer",
    "PatchMisalignmentEstimate",
    "TomogramMisalignmentEstimate",
    "estimate_patch_misalignment",
    "estimate_tomogram_misalignment",
    "load_pretrained_model",
    "score_patches",
]
