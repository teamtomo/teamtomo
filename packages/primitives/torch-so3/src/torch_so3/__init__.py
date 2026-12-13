"""Generate uniform 3D euler angles (ZYZ)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-so3")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Josh Dickerson"
__email__ = "jdickerson@berkeley.edu"

from .angular_error import uniform_grid_with_max_error, worst_case_angular_error
from .angular_ranges import SymmetryRanges, get_symmetry_ranges
from .base_s2_grid import (
    cartesian_base_grid,
    healpix_base_grid,
    healpix_sectored_base_grid,
    uniform_base_grid,
)
from .hierarchical_s2_grid import GridLevel, HierarchicalS2Grid
from .local_so3_sampling import get_local_high_resolution_angles, get_roll_angles
from .point_groups import point_group_operators, symmetric_geodesic_distance
from .uniform_so3_sampling import get_sectored_euler_angles, get_uniform_euler_angles

__all__ = [
    "GridLevel",
    "HierarchicalS2Grid",
    "SymmetryRanges",
    "cartesian_base_grid",
    "get_local_high_resolution_angles",
    "get_roll_angles",
    "get_sectored_euler_angles",
    "get_symmetry_ranges",
    "get_uniform_euler_angles",
    "healpix_base_grid",
    "healpix_sectored_base_grid",
    "point_group_operators",
    "symmetric_geodesic_distance",
    "uniform_base_grid",
    "uniform_grid_with_max_error",
    "worst_case_angular_error",
]
