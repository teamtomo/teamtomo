"""GPU interop helpers: raw device addresses, Metal heap residency, launch prep.

They live in ``teamtomo_mojo_utils.gpu``, shared with the other TeamTomo Mojo
packages; see there.
"""

from teamtomo_mojo_utils.gpu import (
    device_address,
    device_index,
    gpu_address,
    pre_launch_sync,
    prepare_launch,
    revive_heaps,
    stream_address,
)

__all__ = [
    "device_address",
    "device_index",
    "gpu_address",
    "pre_launch_sync",
    "prepare_launch",
    "revive_heaps",
    "stream_address",
]
