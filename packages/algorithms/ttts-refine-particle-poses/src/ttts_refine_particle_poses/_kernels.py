"""Loading and launching the Mojo GPU kernels of `scoring`.

Built and cached on first use by teamtomo-mojo-utils. CPU tensors, and any machine
where the kernels cannot be built, use the torch reference.
"""

from __future__ import annotations

import pathlib

import torch
from teamtomo_mojo_utils import KernelLoader
from teamtomo_mojo_utils.gpu import device_index, prepare_launch

KERNELS = KernelLoader(
    pathlib.Path(__file__).resolve().parent / "_mojo",
    {"gpu": "particle_poses_gpu"},
    package="ttts-refine-particle-poses",
)


def use_mojo(device: torch.device) -> bool:
    """Whether the kernels can run on a device; says why if a GPU has to go without."""
    if device.type not in ("cuda", "mps"):
        return False
    error = KERNELS.load_error("gpu")
    if error is not None:
        KERNELS.report_fallback("gpu", error)
    return error is None


def _launch(name: str, sizes: tuple[int, ...], *buffers: torch.Tensor) -> None:
    device = buffers[0].device
    buffers = tuple(b.contiguous().resolve_conj().resolve_neg() for b in buffers)
    # first, because it may compile for seconds: `prepare_launch` makes the buffers
    # resident on Metal, and idle ones are evicted (and read as zeros) within a second
    kernel = getattr(KERNELS.kernels("gpu"), name)
    session = KERNELS.device_session(device_index(device))
    addresses = prepare_launch(device, buffers)
    kernel(session, sizes, addresses)


def correlate(
    reference: torch.Tensor,
    poses: torch.Tensor,
    dft: torch.Tensor,
    transfer: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """See `scoring.correlate`."""
    n, r, t = poses.shape[:3]
    b, d = dft.shape[-2], reference.shape[0]
    shape = (n, r, t, b, b // 2 + 1)
    product = torch.empty(shape, dtype=torch.complex64, device=dft.device)
    power = torch.empty(shape, device=dft.device)
    _launch(
        "correlate_gpu", (n, r, t, b, d, 0),
        reference, poses, dft, transfer, scale, product, power,
    )  # fmt: skip
    return product, power.sum(dim=(-3, -2, -1))


def sample_over_tilts(maps: torch.Tensor, yx: torch.Tensor) -> torch.Tensor:
    """See `scoring.sample_over_tilts`."""
    n, r, t, m, _ = maps.shape
    j = yx.shape[1]
    total = torch.empty(n, r, j, device=maps.device)
    _launch("sum_tilts_gpu", (n, r, t, m, 0, j), maps, yx, total)
    return total
