"""Average particles from the images of a tilt series."""

from importlib.metadata import PackageNotFoundError, version

from .average import ParticleAverage

try:
    __version__ = version("ttts-particle-averaging")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = ["ParticleAverage"]
