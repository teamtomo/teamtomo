"""A smooth 2D movement of every tilt image."""

from __future__ import annotations

import functools

import torch
from torch_cubic_spline_grids import CubicBSplineGrid1d

from torch_cryo_image_models.exposure import shifts_to_device


@functools.cache
def _cardinal_grids(n: int) -> tuple[CubicBSplineGrid1d, ...]:
    """Interpolating cubic B-splines through unit impulses on ``n`` nodes."""
    grids = []
    for i in range(n):
        impulse = torch.zeros(n)
        impulse[i] = 1.0
        grid = CubicBSplineGrid1d.from_interpolants_at_control_points(impulse)
        grid.requires_grad_(False)
        grids.append(grid)
    return tuple(grids)


def cardinal_basis(u: torch.Tensor, n: int) -> torch.Tensor:
    """``(..., n)`` weights of the ``n`` nodes at coordinates ``u`` in [0, 1]."""
    flat = u.reshape(-1).clamp(0, 1)
    basis = torch.stack(
        [g.to(flat.device)(flat).reshape(-1) for g in _cardinal_grids(n)], dim=-1
    )
    return basis.reshape(*u.shape, n)


class MovementGrid:
    """Per-tilt 2D image deformation on a coarse lattice of movement nodes.

    Each tilt has a ``(gh, gw)`` lattice of node values (Å) for the x and y
    movement, spread over the image from edge to edge, interpolated with a
    cubic B-spline through the nodes and *subtracted* from the projected
    position. ``nodes`` is a plain tensor and may require grad:
    the shift is linear in it, so gradients flow straight through.

    An instance is a ``local_shifts_2d`` callable for a
    `torch_cryo_image_models.TiltSeries`. It wraps any ``local_shifts_2d``
    the series already had, so the movement is added on top of it.

    Parameters
    ----------
    nodes: torch.Tensor
        ``(n_tilts, 2, gh, gw)`` movement node values in Å; channel 0 is x,
        channel 1 is y.
    image_shape: tuple[float, float]
        ``(h, w)`` image extent in Å (the full field of view), which the
        lattice spans.
    base: callable or None
        Existing ``local_shifts_2d`` to keep.
    """

    def __init__(self, nodes, image_shape, base=None):
        if nodes.ndim != 4 or nodes.shape[1] != 2:
            raise ValueError(
                f"nodes must be (n_tilts, 2, gh, gw), got {tuple(nodes.shape)}"
            )
        self.nodes = nodes
        self.image_shape = tuple(float(s) for s in image_shape)
        self.base = base

    def to(self, device: torch.device | str) -> MovementGrid:
        """A new MovementGrid on the device; this one is unchanged.

        Parameters
        ----------
        device: torch.device | str
            Device to move the nodes, and `base` if it has a ``to`` method, to.

        Returns
        -------
        MovementGrid
            A grid with the same movement, on ``device``.
        """
        base = shifts_to_device(self.base, device)
        return MovementGrid(self.nodes.to(device), self.image_shape, base)

    def __call__(self, projected_yx: torch.Tensor) -> torch.Tensor:
        """Shifts in Å at `(n_points, n_tilts, 2)` yx positions from the centre."""
        h, w = self.image_shape
        gh, gw = self.nodes.shape[-2:]
        v = (projected_yx[..., 0] + h / 2) / h
        u = (projected_yx[..., 1] + w / 2) / w
        by = cardinal_basis(v, gh)  # (p, t, gh)
        bx = cardinal_basis(u, gw)  # (p, t, gw)
        nodes = self.nodes.to(projected_yx.dtype)
        # movement[p, t, c] = sum_ij by[p,t,i] bx[p,t,j] nodes[t,c,i,j]
        movement_xy = torch.einsum("pti,ptj,tcij->ptc", by, bx, nodes)
        shifts = -movement_xy.flip(-1)  # (x, y) movement -> (y, x) shift
        if self.base is not None:
            shifts = shifts + self.base(projected_yx)
        return shifts
