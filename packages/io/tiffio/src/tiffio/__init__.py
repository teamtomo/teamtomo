"""Read TIFF movies and gain references, quickly."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tiffio")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .functions import read, read_header
from .header import TIFFHeader

__all__ = ["TIFFHeader", "read", "read_header"]
