"""Project 3D density models into tilt images, fit them per tilt, subtract them."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ttts-signal-subtraction")
except PackageNotFoundError:
    __version__ = "uninstalled"

from ttts_signal_subtraction.fit import refine_model, subtract_model
from ttts_signal_subtraction.project import project_voxels, voxel_projection_matrices
from ttts_signal_subtraction.transfer import (
    apply_transfer,
    fit_transfer,
    lowpass_filter,
    radial_shells,
)

__all__ = [
    "apply_transfer",
    "fit_transfer",
    "lowpass_filter",
    "project_voxels",
    "radial_shells",
    "refine_model",
    "subtract_model",
    "voxel_projection_matrices",
]
