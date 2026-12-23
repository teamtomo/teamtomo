"""Read electron event representation (EER) files in Python.

- `read` / `read_frames` -- EER frames as numpy arrays.
- `render` -- frames summed to a target dose per output frame (numpy).
- `render_groups` -- the fast path: decode, render (optionally at 2x / 4x
  super-resolution) and sum groups of frames into torch tensors, on CPU or
  GPU, yielded one group at a time.
- `read_header` -- the acquisition metadata (`EERHeader`).

The decoder is native Mojo code where it is installed (Linux, Apple Silicon
macOS), else ``tifffile`` + ``imagecodecs``; see `eerfile.backend`.
"""

import os
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("eerfile")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from ._mojo_backend import MojoFallbackError, MojoFallbackWarning
from ._render import GroupIterator, render_frame_groups, render_groups
from .backend import get_backend, mojo_available, set_backend, use_backend
from .data_models import EERHeader
from .read_eer import read, read_frames
from .render_eer import render


def read_header(file: str | os.PathLike) -> EERHeader:
    """The acquisition metadata of an EER file (from its first page).

    Parameters
    ----------
    file: os.PathLike
        The EER file.

    Returns
    -------
    header: EERHeader
        Parsed EER header.
    """
    from ._tiff import read_layout

    layout = read_layout(file)
    header = EERHeader.from_metadata(layout.metadata())
    header.orientation = layout.orientation
    return header


__all__ = [
    "EERHeader",
    "GroupIterator",
    "MojoFallbackError",
    "MojoFallbackWarning",
    "get_backend",
    "mojo_available",
    "read",
    "read_frames",
    "read_header",
    "render",
    "render_frame_groups",
    "render_groups",
    "set_backend",
    "use_backend",
]
