"""Support code shared by the TeamTomo packages with Mojo kernels.

- :mod:`teamtomo_mojo_utils.build` -- build a Mojo extension module, cache the
  build (keyed on the sources, the toolchain, the Python environment and the
  machine) and load it.
- :mod:`teamtomo_mojo_utils.loader` -- :class:`KernelLoader`: a package's CPU
  and GPU kernel modules, loaded once per process on first use, the reason when
  they can't be, and one ``DeviceSession`` per GPU.
- :mod:`teamtomo_mojo_utils.gpu` -- hand torch GPU tensors to the Mojo GPU
  kernels in place: raw device addresses (CUDA, Metal), torch's CUDA stream,
  and Metal heap residency.
- :mod:`teamtomo_mojo_utils.testing` -- skip marks for the kernel tests.
- ``mojo/`` (:data:`MOJO_INCLUDE_DIR`) -- the Mojo sources the packages share:
  ``DeviceSession``.

This is internal support code of torch-fourier-slice and
torch-image-interpolation, installed with them where Mojo is (Linux and Apple
Silicon macOS); its API may change between their releases.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("teamtomo-mojo-utils")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .build import (
    MOJO_INCLUDE_DIR,
    MojoBuildError,
    MojoLoadError,
    MojoNotInstalledError,
    load_extension,
)
from .loader import KernelLoader, MojoForkedError

__all__ = [
    "MOJO_INCLUDE_DIR",
    "KernelLoader",
    "MojoBuildError",
    "MojoForkedError",
    "MojoLoadError",
    "MojoNotInstalledError",
    "load_extension",
]
