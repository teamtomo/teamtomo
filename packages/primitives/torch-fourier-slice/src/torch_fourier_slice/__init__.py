"""Fourier slicing on images and volumes.

Projections and backprojections of images and volumes, and the central slices
and central lines of their DFTs, in PyTorch.

The compute kernels are written in Mojo. Importing this package builds and loads
them; where that fails, every function falls back to the same API in plain torch,
:mod:`torch_fourier_slice.reference`. :func:`mojo_kernels_available` says which
one is in use.

**Real-space layer**: real volumes and images in and out. These handle the
padding, the FFTs and the gridding correction:

- :func:`project_3d_to_2d` / :func:`backproject_2d_to_3d` (+ ``_multichannel``);
- :func:`project_2d_to_1d` (+ ``_multichannel``), posed by a direction.

**Fourier layer**: rfft in and out, with **DC at the array origin** (as
``torch.fft.rfftn`` returns it, not fftshifted). Each extraction (gather) has
its adjoint insertion (scatter):

- central slices, posed by a rotation matrix: 3D volume <-> 2D slices,
  :func:`extract_central_slices_rfft_3d` / :func:`insert_central_slices_rfft_3d`;
- central lines, posed by a direction: 3D volume <-> 1D lines,
  :func:`extract_central_lines_rfft_3d` / :func:`insert_central_lines_rfft_3d`,
  and 2D image <-> 1D lines, :func:`extract_central_lines_rfft_2d` /
  :func:`insert_central_lines_rfft_2d`.

:mod:`torch_fourier_slice.experimental` is the same API under its old name.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-fourier-slice")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

# the old name of the package, and the plain-torch implementation
from . import experimental as experimental
from . import reference as reference
from .experimental import (
    backproject_2d_to_3d,
    backproject_2d_to_3d_multichannel,
    extract_central_lines_rfft_2d,
    extract_central_lines_rfft_2d_multichannel,
    extract_central_lines_rfft_3d,
    extract_central_lines_rfft_3d_multichannel,
    extract_central_slices_rfft_3d,
    extract_central_slices_rfft_3d_multichannel,
    insert_central_lines_rfft_2d,
    insert_central_lines_rfft_2d_multichannel,
    insert_central_lines_rfft_3d,
    insert_central_lines_rfft_3d_multichannel,
    insert_central_slices_rfft_3d,
    insert_central_slices_rfft_3d_multichannel,
    mojo_kernels_available,
    project_2d_to_1d,
    project_2d_to_1d_multichannel,
    project_3d_to_2d,
    project_3d_to_2d_multichannel,
)

__all__ = [
    "backproject_2d_to_3d",
    "backproject_2d_to_3d_multichannel",
    "extract_central_lines_rfft_2d",
    "extract_central_lines_rfft_2d_multichannel",
    "extract_central_lines_rfft_3d",
    "extract_central_lines_rfft_3d_multichannel",
    "extract_central_slices_rfft_3d",
    "extract_central_slices_rfft_3d_multichannel",
    "insert_central_lines_rfft_2d",
    "insert_central_lines_rfft_2d_multichannel",
    "insert_central_lines_rfft_3d",
    "insert_central_lines_rfft_3d_multichannel",
    "insert_central_slices_rfft_3d",
    "insert_central_slices_rfft_3d_multichannel",
    "mojo_kernels_available",
    "project_2d_to_1d",
    "project_2d_to_1d_multichannel",
    "project_3d_to_2d",
    "project_3d_to_2d_multichannel",
]
