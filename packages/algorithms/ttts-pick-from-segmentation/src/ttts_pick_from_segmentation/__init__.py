"""Pick oriented particles from segmentations of tomograms."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ttts-pick-from-segmentation")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from ._density import orient_to_density
from ._features import PICKERS, Picker, pick_from_segmentation
from ._picks import Picks, orient_to_surface

__all__ = [
    "PICKERS",
    "Picker",
    "Picks",
    "orient_to_density",
    "orient_to_surface",
    "pick_from_segmentation",
]
