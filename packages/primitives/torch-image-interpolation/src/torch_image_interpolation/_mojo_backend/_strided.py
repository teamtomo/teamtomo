"""Strided tensor arguments for the kernels: no copy of non-contiguous inputs.

They live in ``teamtomo_mojo_utils.strided``, shared with torch-fourier-slice;
see there. teamtomo-mojo-utils is installed with this package where ``mojo`` is.
Where it isn't, no kernel is ever launched (the kernels are reported as not
installed), and these are defined to raise why.
"""

from __future__ import annotations

try:
    from teamtomo_mojo_utils.strided import (
        StridedArg,
        is_dense,
        resolved,
        strided_arg,
    )
except ImportError:  # installed with mojo, on the platforms with its wheels

    def _unavailable(*args: object, **kwargs: object) -> object:
        from ._kernels import gpu_kernels

        gpu_kernels()  # raises MojoNotInstalledError
        raise AssertionError("unreachable")

    StridedArg = tuple  # type: ignore[assignment,misc]
    is_dense = resolved = strided_arg = _unavailable  # type: ignore[assignment]


__all__ = ["StridedArg", "is_dense", "resolved", "strided_arg"]
