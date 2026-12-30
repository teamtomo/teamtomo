"""Refine cryo-ET tilt-series alignment by minimising a learned misalignment score.

A PyTorch port of the alignment loop of MissAlignment
(Chaillet et al., https://github.com/warpem/miss-alignment), built on
teamtomo's differentiable subvolume reconstruction and the pretrained easymode
scoring networks from ``torch-estimate-tomogram-misalignment``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-tsa-minimize-learned-misalignment")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from torch_tsa_minimize_learned_misalignment._geometry import (
    MovementGrid,
    alignment_error,
    patch_positions,
    patch_sample_fractions,
)
from torch_tsa_minimize_learned_misalignment._images import (
    crop_for_downsampling,
    fourier_downsample,
    preprocess_images,
)
from torch_tsa_minimize_learned_misalignment._objective import (
    ScoringProblem,
    evaluate,
    patch_scores,
    prune_patches,
    select_sample_patches,
)
from torch_tsa_minimize_learned_misalignment._optimize import (
    optimize_global,
    optimize_movement_grid,
    run_anchoring,
)
from torch_tsa_minimize_learned_misalignment.minimize import (
    PRETRAINED_SCHEDULE,
    SHORT_SCHEDULE,
    LearnedMisalignmentResult,
    Step,
    minimize_learned_misalignment,
)

__all__ = [
    "PRETRAINED_SCHEDULE",
    "SHORT_SCHEDULE",
    "LearnedMisalignmentResult",
    "MovementGrid",
    "ScoringProblem",
    "Step",
    "alignment_error",
    "crop_for_downsampling",
    "evaluate",
    "fourier_downsample",
    "minimize_learned_misalignment",
    "optimize_global",
    "optimize_movement_grid",
    "patch_positions",
    "patch_sample_fractions",
    "patch_scores",
    "preprocess_images",
    "prune_patches",
    "run_anchoring",
    "select_sample_patches",
]
