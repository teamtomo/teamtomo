"""Turning templates."""

import math

import torch
from torch_fourier_rescale import fourier_rescale_3d
from torch_grid_utils import coordinate_grid
from torch_image_interpolation import sample_image_3d

from .limits import fibonacci_sphere

# the template is sampled this much finer before it is turned: linear interpolation
# between its own voxels would blur it
UPSAMPLE = 4


def upsample_template(template: torch.Tensor) -> torch.Tensor:
    """A cubic template of even side, sampled `UPSAMPLE` times finer."""
    side = UPSAMPLE * template.shape[-1]
    return fourier_rescale_3d(template, target_shape=(side,) * 3)[0]


def turn_template(
    fine: torch.Tensor, rotations: torch.Tensor, box: int
) -> torch.Tensor:
    """`(r, b, b, b)` templates in some rotations, from an upsampled one."""
    grid = coordinate_grid((box,) * 3, device=fine.device).float() - box // 2
    turned = []
    for some in rotations.split(8):
        points = torch.einsum("zyxi,rij->rzyxj", grid, some) + box // 2
        turned.append(sample_image_3d(fine, UPSAMPLE * points))
        if fine.device.type == "mps":  # what is queued keeps its memory
            torch.mps.synchronize()
    return torch.cat(turned)


def average_over_rotations(
    template: torch.Tensor, largest: float, n: int = 128
) -> torch.Tensor:
    """Mean of a cubic template turned by all angles up to `largest` degrees."""
    # evenly spread axes, with angles that fill a ball evenly
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    angle = torch.linspace(0, 1, n)[order] ** (1 / 3) * math.radians(largest)
    x, y, z = fibonacci_sphere(n).T * angle
    zero = torch.zeros(n)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1)
    rotations = torch.linalg.matrix_exp(skew.unflatten(-1, (3, 3)))

    fine = upsample_template(template)
    out = torch.zeros_like(template)
    for some in rotations.to(template.device).split(8):
        out += turn_template(fine, some, template.shape[-1]).sum(dim=0) / n
    return out
