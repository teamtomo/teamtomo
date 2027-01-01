"""Read Gatan DigitalMicrograph files (DM3 and DM4), quickly."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("dmfile")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .functions import read, read_header
from .header import DMHeader, DMImage
from .tags import ArrayInFile

__all__ = ["ArrayInFile", "DMHeader", "DMImage", "read", "read_header"]
