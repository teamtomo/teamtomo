"""Support code shared by the TeamTomo packages with Mojo kernels.

- :mod:`teamtomo_mojo_utils.build` -- build a Mojo extension module, cache the
  build (keyed on the sources, the toolchain, the Python environment and the
  machine) and load it.
- :mod:`teamtomo_mojo_utils.loader` -- :class:`KernelLoader`: a package's CPU
  and GPU kernel modules, loaded once per process on first use, the reason when
  they can't be, and one ``DeviceSession`` per GPU.
- :mod:`teamtomo_mojo_utils.fallback` -- the loud warning (or, with
  ``TEAMTOMO_MOJO_STRICT``, error) when a package runs without its kernels: the
  cause, classified, and a fix that works on this platform.
- :mod:`teamtomo_mojo_utils.gpu` -- hand torch GPU tensors to the Mojo GPU
  kernels in place: raw device addresses (CUDA, Metal), torch's CUDA stream,
  and Metal heap residency.
- :mod:`teamtomo_mojo_utils.strided` -- describe a tensor as it lies (address,
  shape, strides) so that a kernel reads a non-contiguous input without a copy.
- :mod:`teamtomo_mojo_utils.testing` -- skip marks for the kernel tests.
- ``mojo/`` (:data:`MOJO_INCLUDE_DIR`) -- the Mojo sources the packages share:
  ``DeviceSession``, ``StridedTensor``, the cubic spline-grid math
  (``teamtomo_spline``) and the Keys cubic convolution weights
  (``teamtomo_cubic``).

This is internal support code of torch-fourier-slice and
torch-image-interpolation, installed with them on every platform (Mojo itself
only where it has wheels: Linux and Apple Silicon macOS); its API may change
between their releases.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("teamtomo-mojo-utils")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .build import (
    MOJO_INCLUDE_DIR,
    MojoBuildError,
    MojoCacheError,
    MojoLoadError,
    MojoNotInstalledError,
    load_extension,
)
from .fallback import (
    QUIET_ENV,
    STRICT_ENV,
    MojoFallbackError,
    MojoFallbackWarning,
    MojoSlowCallWarning,
    report_fallback,
    report_slow_call,
)
from .loader import KernelLoader, MojoForkedError

__all__ = [
    "MOJO_INCLUDE_DIR",
    "QUIET_ENV",
    "STRICT_ENV",
    "KernelLoader",
    "MojoBuildError",
    "MojoCacheError",
    "MojoFallbackError",
    "MojoFallbackWarning",
    "MojoForkedError",
    "MojoLoadError",
    "MojoNotInstalledError",
    "MojoSlowCallWarning",
    "load_extension",
    "report_fallback",
    "report_slow_call",
]
