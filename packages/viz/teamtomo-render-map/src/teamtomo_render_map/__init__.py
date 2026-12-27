"""Fast pictures of cryo-EM maps: marching cubes, soft light and outlines."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("teamtomo-render-map")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .marching_cubes import Surface, marching_cubes, remove_dust
from .render import render_map, render_surface, render_tilt_images, soft_light

__all__ = [
    "Surface",
    "marching_cubes",
    "remove_dust",
    "render_map",
    "render_surface",
    "render_tilt_images",
    "soft_light",
]
