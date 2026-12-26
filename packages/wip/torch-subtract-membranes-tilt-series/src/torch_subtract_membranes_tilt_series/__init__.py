"""Model membranes in 3D and subtract them from cryo-ET tilt images."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-subtract-membranes-tilt-series")
except PackageNotFoundError:
    __version__ = "uninstalled"

from torch_subtract_membranes_tilt_series.fit import (
    apply_transfer,
    fit_transfer,
    lowpass_filter,
    radial_shells,
)
from torch_subtract_membranes_tilt_series.geometry import (
    MembraneGeometry,
    membrane_geometry,
    orient_normals,
    upsample_geometry,
)
from torch_subtract_membranes_tilt_series.model import MembraneModel
from torch_subtract_membranes_tilt_series.project import (
    project_voxels,
    voxel_projection_matrices,
)
from torch_subtract_membranes_tilt_series.subtract import (
    model_membranes,
    subtract_membranes,
)

__all__ = [
    "MembraneGeometry",
    "MembraneModel",
    "apply_transfer",
    "fit_transfer",
    "lowpass_filter",
    "membrane_geometry",
    "model_membranes",
    "orient_normals",
    "project_voxels",
    "radial_shells",
    "subtract_membranes",
    "upsample_geometry",
    "voxel_projection_matrices",
]
