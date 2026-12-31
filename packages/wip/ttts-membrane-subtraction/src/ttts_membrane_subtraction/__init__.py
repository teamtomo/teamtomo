"""Model membranes in 3D and subtract them from cryo-ET tilt images."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ttts-membrane-subtraction")
except PackageNotFoundError:
    __version__ = "uninstalled"

from ttts_membrane_subtraction.geometry import (
    MembraneGeometry,
    membrane_geometry,
    orient_normals,
    upsample_geometry,
)
from ttts_membrane_subtraction.model import MembraneModel
from ttts_membrane_subtraction.subtract import model_membranes, subtract_membranes

__all__ = [
    "MembraneGeometry",
    "MembraneModel",
    "membrane_geometry",
    "model_membranes",
    "orient_normals",
    "subtract_membranes",
    "upsample_geometry",
]
