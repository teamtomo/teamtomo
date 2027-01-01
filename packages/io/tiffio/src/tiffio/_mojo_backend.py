"""The Mojo kernels: unpacking and packing strips.

``tiff_cpu`` (``_mojo/tiff_cpu.mojo``) is compiled, cached and loaded on its first
use by ``teamtomo_mojo_utils.KernelLoader``. Where it can't be had (Windows,
Intel macOS, a failed build) imagecodecs, zlib and numpy do the same work, and a
``MojoFallbackWarning`` says why, once per process (``TEAMTOMO_MOJO_QUIET=1``
silences it, ``TEAMTOMO_MOJO_STRICT=1`` makes it an error).
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, Any

from teamtomo_mojo_utils import KernelLoader

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_MOJO_DIR = pathlib.Path(__file__).resolve().parent / "_mojo"
KERNELS = KernelLoader(_MOJO_DIR, {"cpu": "tiff_cpu"}, package="tiffio")


def _kernels() -> ModuleType | None:
    """The loaded ``tiff_cpu`` module, or None after warning why it isn't."""
    error = KERNELS.load_error("cpu")
    if error is None:
        return KERNELS.kernels("cpu")
    KERNELS.report_fallback("cpu", error, instead="imagecodecs, zlib and numpy")
    return None


def read_kernel() -> Callable[..., Any] | None:
    """The kernel that reads a range of strips, or None."""
    module = _kernels()
    return None if module is None else module.read


def pack_kernel() -> Callable[..., Any] | None:
    """The kernel that packs a range of strips, or None."""
    module = _kernels()
    return None if module is None else module.pack
