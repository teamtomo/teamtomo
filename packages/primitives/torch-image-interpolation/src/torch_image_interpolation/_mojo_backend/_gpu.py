"""GPU interop helpers: raw device addresses, Metal heap residency, the stream.

They live in ``teamtomo_mojo_utils.gpu``, shared with torch-fourier-slice; see
there. teamtomo-mojo-utils is installed with this package where ``mojo`` is.
Where it isn't, no kernel is ever launched (the kernels are reported as not
installed), and these are defined to raise why.
"""

from __future__ import annotations

try:
    from teamtomo_mojo_utils.gpu import (
        device_address,
        device_index,
        gpu_address,
        pre_launch_sync,
        revive_heaps,
        stream_address,
    )
except ImportError:  # installed with mojo, on the platforms with its wheels

    def _unavailable(*args: object) -> object:
        from ._kernels import gpu_kernels

        gpu_kernels()  # raises MojoNotInstalledError
        raise AssertionError("unreachable")

    device_address = device_index = _unavailable  # type: ignore[assignment]
    pre_launch_sync = stream_address = _unavailable  # type: ignore[assignment]


__all__ = [
    "device_address",
    "device_index",
    "gpu_address",
    "pre_launch_sync",
    "revive_heaps",
    "stream_address",
]
