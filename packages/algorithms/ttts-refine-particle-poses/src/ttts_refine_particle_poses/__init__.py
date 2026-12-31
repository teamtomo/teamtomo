"""Search and refine the poses of particles in the images of a tilt series."""

from importlib.metadata import PackageNotFoundError, version

from .branch_and_bound import Level, levels_for, search_poses_branch_and_bound
from .gradient import refine_poses_gradient, search_poses_multistart
from .model import predict_images, prepare_reference, tilt_scale_terms
from .poses import Poses
from .rotations import (
    local_rotations,
    offset_grid,
    relax_symmetry,
    rotation_from_vector,
)
from .scoring import score_poses
from .search import search_poses_global, search_poses_local

try:
    __version__ = version("ttts-refine-particle-poses")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = [
    "Level",
    "Poses",
    "levels_for",
    "local_rotations",
    "offset_grid",
    "predict_images",
    "prepare_reference",
    "refine_poses_gradient",
    "relax_symmetry",
    "rotation_from_vector",
    "score_poses",
    "search_poses_branch_and_bound",
    "search_poses_global",
    "search_poses_local",
    "search_poses_multistart",
    "tilt_scale_terms",
]
