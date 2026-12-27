"""Loading and launching the Mojo GPU kernels.

Built and cached on first use by teamtomo-mojo-utils. CPU tensors, and any machine
where the kernels cannot be built, use the torch reference.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from teamtomo_mojo_utils import KernelLoader
from teamtomo_mojo_utils.gpu import device_index, prepare_launch

if TYPE_CHECKING:
    import torch

KERNELS = KernelLoader(
    pathlib.Path(__file__).resolve().parent / "_mojo",
    {"gpu": "render_map_gpu"},
    package="teamtomo-render-map",
)


def use_mojo(device: torch.device) -> bool:
    """Whether the kernels can run on a device; says why if a GPU has to go without."""
    if device.type not in ("cuda", "mps"):
        return False
    error = KERNELS.load_error("gpu")
    if error is not None:
        KERNELS.report_fallback("gpu", error)
    return error is None


def launch(
    name: str, sizes: tuple[int, int, int, int], value: float, *buffers: torch.Tensor
) -> None:
    """Run a kernel on contiguous buffers of one device; it writes the last ones."""
    device = buffers[0].device
    # first, because it may compile for seconds: `prepare_launch` makes the buffers
    # resident on Metal, and idle ones are evicted (and read as zeros) within a second
    kernel = getattr(KERNELS.kernels("gpu"), f"{name}_gpu")
    session = KERNELS.device_session(device_index(device))
    kernel(session, (*sizes, value), prepare_launch(device, buffers))
