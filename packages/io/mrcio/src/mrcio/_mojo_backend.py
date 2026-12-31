"""The Mojo kernels: converting values as they are read, and their statistics.

``mrc_cpu`` (``_mojo/mrc_cpu.mojo``) is compiled, cached and loaded on its first
use by ``teamtomo_mojo_utils.KernelLoader``. Where it can't be had (Windows,
Intel macOS, a failed build) numpy does the same work, and a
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
KERNELS = KernelLoader(_MOJO_DIR, {"cpu": "mrc_cpu"}, package="mrcio")


def kernels() -> ModuleType | None:
    """The loaded ``mrc_cpu`` module, or None after warning why it isn't."""
    error = KERNELS.load_error("cpu")
    if error is None:
        return KERNELS.kernels("cpu")
    KERNELS.report_fallback("cpu", error, instead="numpy")
    return None


def read_kernel() -> Callable[..., Any] | None:
    """The kernel that reads and converts a range of values, or None."""
    module = kernels()
    return None if module is None else module.read


def write_kernel() -> Callable[..., Any] | None:
    """The kernel that writes a range of values, for their statistics, or None."""
    module = kernels()
    return None if module is None else module.write
