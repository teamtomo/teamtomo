"""Find membrane proteins by matching a template along segmented membranes."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ttts-membrane-template-matching")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from .matching import match_membrane_template, particles_to_star
from .surface import membrane_orientation_limit
from .template import (
    MembraneTemplate,
    find_membrane_in_structure,
    template_from_map,
    template_from_structure,
)

__all__ = [
    "MembraneTemplate",
    "find_membrane_in_structure",
    "match_membrane_template",
    "membrane_orientation_limit",
    "particles_to_star",
    "template_from_map",
    "template_from_structure",
]
