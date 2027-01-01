"""Read and write MRC files, quickly."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mrcio")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .functions import memmap, read, read_header, write
from .header import MRCHeader

__all__ = ["MRCHeader", "memmap", "read", "read_header", "write"]
