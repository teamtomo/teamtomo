"""A Python package for reading and writing IMOD etomo alignment files."""

from importlib.metadata import PackageNotFoundError, version

from .imod_utils import alignment_to_xf, df_to_xf, xf_to_alignment
from .io import read
from .utils import read_tlt, read_xf, write_tlt, write_xf

try:
    __version__ = version("etomofiles")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = [
    "__version__",
    "alignment_to_xf",
    "df_to_xf",
    "read",
    "read_tlt",
    "read_xf",
    "write_tlt",
    "write_xf",
    "xf_to_alignment",
]
