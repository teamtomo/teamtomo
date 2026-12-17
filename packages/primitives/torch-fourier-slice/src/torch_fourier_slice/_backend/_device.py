"""GPU interop helpers: raw device addresses, Metal heap residency, launch prep.

They live in ``teamtomo_mojo_utils.gpu``, shared with torch-image-interpolation;
see there. teamtomo-mojo-utils is installed with this package where ``mojo`` is.
Where it isn't, no kernel is ever launched (the loader reports the kernels as not
installed), and only a :func:`prepare_launch` that raises why is defined.
"""

from __future__ import annotations

try:
    from teamtomo_mojo_utils.gpu import (
        device_address,
        device_index,
        gpu_address,
        pre_launch_sync,
        prepare_launch,
        revive_heaps,
        stream_address,
    )
except ImportError:  # installed with mojo, on the platforms with its wheels

    def prepare_launch(device: object, bufs: tuple) -> tuple:  # type: ignore[misc]
        """Without teamtomo-mojo-utils there are no kernels: raise why."""
        from ._loader import gpu_kernels

        gpu_kernels()  # raises MojoNotInstalledError
        raise AssertionError("unreachable")


__all__ = [
    "device_address",
    "device_index",
    "gpu_address",
    "pre_launch_sync",
    "prepare_launch",
    "revive_heaps",
    "stream_address",
]
