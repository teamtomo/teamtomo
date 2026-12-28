"""Fourier slicing on images and volumes.

Projections and backprojections of images and volumes, and the central slices
and central lines of their DFTs, in PyTorch.

The compute kernels are written in Mojo (using the ``max`` package for GPU
support). They are built and loaded the first time a function needs them; where
that fails, every function falls back to the same operations in plain torch.
`mojo_kernels_available` says whether the kernels can be used, and
`set_backend` / `use_backend` (or the ``TORCH_FOURIER_SLICE_BACKEND``
environment variable) select ``"mojo"`` or ``"reference"`` explicitly instead of the
default ``"auto"``. `torch_fourier_slice.reference` holds every function
pinned to the reference backend.

Each function follows its input tensor's device: a CPU tensor runs the
multithreaded CPU kernel, an ``mps`` / ``cuda`` tensor runs the GPU kernel on
that device. Output is returned on that device.

**Real-space layer**: real volumes and images in and out. These handle the
padding, the FFTs and the gridding correction:

- `project_3d_to_2d` / `backproject_2d_to_3d` (+ ``_multichannel``);
- `project_2d_to_1d` (+ ``_multichannel``), posed by a direction.

`gridding_correction` is that correction on its own, for callers that use the
Fourier layer directly.

**Fourier layer**: rfft in and out, with **DC at the array origin** (as
``torch.fft.rfftn`` returns it, not fftshifted). Each extraction (gather) has
its adjoint insertion (scatter):

- central slices, posed by a rotation matrix: 3D volume <-> 2D slices,
  `extract_central_slices_rfft_3d` / `insert_central_slices_rfft_3d`;
- central lines, posed by a direction: 3D volume <-> 1D lines,
  `extract_central_lines_rfft_3d` / `insert_central_lines_rfft_3d`,
  and 2D image <-> 1D lines, `extract_central_lines_rfft_2d` /
  `insert_central_lines_rfft_2d`.

All are differentiable w.r.t. their volume/slice/line data, their pose
(rotations or directions), their 2D / 3D shifts, the slices' magnification
(``transform_matrix``), and -- for the insertions -- their weights. The Mojo
kernels give first derivatives; for higher orders or ``torch.func`` transforms
use the reference backend.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-fourier-slice")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from ._backend._loader import mojo_kernels_available
from ._gridding import gridding_correction

# names removed in 0.7.0: importable, and raise with the replacement when called
from ._removed import (
    RemovedInTorchFourierSlice07Error,
)
from ._removed import (
    extract_central_slices_rfft_2d as extract_central_slices_rfft_2d,
)
from ._removed import (
    transform_slice_2d as transform_slice_2d,
)
from ._removed import (
    transform_slice_2d_multichannel as transform_slice_2d_multichannel,
)
from .backend import (
    MojoFallbackError,
    MojoFallbackWarning,
    MojoSlowCallWarning,
    get_backend,
    set_backend,
    use_backend,
)
from .backproject import (
    backproject_2d_to_3d,
    backproject_2d_to_3d_multichannel,
)
from .extraction import (
    extract_central_lines_rfft_2d,
    extract_central_lines_rfft_2d_multichannel,
    extract_central_lines_rfft_3d,
    extract_central_lines_rfft_3d_multichannel,
    extract_central_slices_rfft_3d,
    extract_central_slices_rfft_3d_multichannel,
)
from .insertion import (
    insert_central_lines_rfft_2d,
    insert_central_lines_rfft_2d_multichannel,
    insert_central_lines_rfft_3d,
    insert_central_lines_rfft_3d_multichannel,
    insert_central_slices_rfft_3d,
    insert_central_slices_rfft_3d_multichannel,
)
from .project import (
    prepare_volume_for_slicing,
    project_2d_to_1d,
    project_2d_to_1d_multichannel,
    project_3d_to_2d,
    project_3d_to_2d_multichannel,
)

# after the modules above: it wraps their functions
from . import reference as reference  # isort: skip

__all__ = [
    "MojoFallbackError",
    "MojoFallbackWarning",
    "MojoSlowCallWarning",
    "RemovedInTorchFourierSlice07Error",
    "backproject_2d_to_3d",
    "backproject_2d_to_3d_multichannel",
    "extract_central_lines_rfft_2d",
    "extract_central_lines_rfft_2d_multichannel",
    "extract_central_lines_rfft_3d",
    "extract_central_lines_rfft_3d_multichannel",
    "extract_central_slices_rfft_3d",
    "extract_central_slices_rfft_3d_multichannel",
    "get_backend",
    "gridding_correction",
    "insert_central_lines_rfft_2d",
    "insert_central_lines_rfft_2d_multichannel",
    "insert_central_lines_rfft_3d",
    "insert_central_lines_rfft_3d_multichannel",
    "insert_central_slices_rfft_3d",
    "insert_central_slices_rfft_3d_multichannel",
    "mojo_kernels_available",
    "prepare_volume_for_slicing",
    "project_2d_to_1d",
    "project_2d_to_1d_multichannel",
    "project_3d_to_2d",
    "project_3d_to_2d_multichannel",
    "reference",
    "set_backend",
    "use_backend",
]
