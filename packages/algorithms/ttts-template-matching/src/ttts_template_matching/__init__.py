"""Find particles in a tilt series by matching a template in 3D."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ttts-template-matching")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from .limits import OrientationLimit
from .matching import TemplateMatches, match_template
from .peaks import find_peaks

__all__ = ["OrientationLimit", "TemplateMatches", "find_peaks", "match_template"]
