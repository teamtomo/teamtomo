"""Packages for reading and writing cryo-EM and cryo-ET data."""

# Import all io packages
try:
    import alnfile
except ImportError:
    alnfile = None  # type: ignore[assignment]

try:
    import dynamotable
except ImportError:
    dynamotable = None  # type: ignore[assignment]

try:
    import eerfile
except ImportError:
    eerfile = None  # type: ignore[assignment]

try:
    import emfile
except ImportError:
    emfile = None  # type: ignore[assignment]

try:
    import etomofiles
except ImportError:
    etomofiles = None  # type: ignore[assignment]

try:
    import imodmodel
except ImportError:
    imodmodel = None  # type: ignore[assignment]

try:
    import mdocfile
except ImportError:
    mdocfile = None  # type: ignore[assignment]

try:
    import mmdf
except ImportError:
    mmdf = None  # type: ignore[assignment]

try:
    import starfile
except ImportError:
    starfile = None  # type: ignore[assignment]

try:
    import tiffio
except ImportError:
    tiffio = None  # type: ignore[assignment]

__all__ = [
    "alnfile",
    "dynamotable",
    "eerfile",
    "emfile",
    "etomofiles",
    "imodmodel",
    "mdocfile",
    "mmdf",
    "starfile",
    "tiffio",
]
