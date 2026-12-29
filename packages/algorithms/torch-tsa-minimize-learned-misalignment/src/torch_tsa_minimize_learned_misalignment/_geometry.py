"""Patch positions, the per-tilt movement grid, recentring and gauge-free errors."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import torch
from torch_cubic_spline_grids import CubicBSplineGrid1d

if TYPE_CHECKING:
    from torch_cryo_image_models import TiltSeries


def patch_positions(
    volume_shape: tuple[float, float, float],
    pixel_spacing: float,
    patch_size: int = 96,
    patch_overlap: float = 0.1,
) -> torch.Tensor:
    """Patch centres covering a volume, as MissAlignment places them.

    ``miss_alignment.alignment.tilt_series.generate_position_grid``: per axis,
    the fewest patches that cover it with a stride of at most
    ``int(patch_size * (1 - patch_overlap))`` px, spread evenly so the outer
    patches touch the edges; one centred patch if the axis is shorter than a
    patch.

    Parameters
    ----------
    volume_shape: tuple[float, float, float]
        ``(d, h, w)`` extent of the tomogram in Å.
    pixel_spacing: float
        Pixel spacing of the reconstruction in Å.
    patch_size: int
        Patch side length in pixels.
    patch_overlap: float
        Fractional overlap between neighbouring patches.

    Returns
    -------
    positions: torch.Tensor
        ``(n, 3)`` patch centres as ``(z, y, x)`` Å relative to the volume
        centre (the frame of ``TiltSeries.project_points``).
    """
    stride = int(patch_size * (1 - patch_overlap))
    patch = patch_size * pixel_spacing
    per_axis = []
    for extent in volume_shape:
        n_px = extent / pixel_spacing
        n = 1 if n_px <= patch_size else math.ceil((n_px - patch_size) / stride) + 1
        if n == 1:
            centres = torch.tensor([extent / 2])
        else:
            centres = torch.linspace(patch / 2, extent - patch / 2, n)
        per_axis.append(centres - extent / 2)
    grid = torch.stack(torch.meshgrid(*per_axis, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3)


def patch_sample_fractions(
    sample_mask: torch.Tensor,
    volume_shape: tuple[float, float, float],
    positions: torch.Tensor,
    patch_extent: float,
    samples_per_axis: int = 8,
) -> torch.Tensor:
    """Fraction of each patch's box inside the volume that is sample.

    The mask is read with trilinear interpolation at ``samples_per_axis**3``
    points spread evenly through each box and averaged over the points inside
    the volume: the mask says nothing about the rest, which coarse patches
    taller than a thin sample mostly are. A box entirely outside gets 0.

    Parameters
    ----------
    sample_mask: torch.Tensor
        ``(d, h, w)`` values in ``[0, 1]`` (1 = sample) covering the whole
        tomogram, at any pixel spacing.
    volume_shape: tuple[float, float, float]
        ``(d, h, w)`` extent in Å that the mask covers, centred on the origin.
    positions: torch.Tensor
        ``(n, 3)`` patch centres, ``(z, y, x)`` Å relative to the volume centre.
    patch_extent: float
        Patch side length in Å.
    samples_per_axis: int
        Mask samples per axis within each box.

    Returns
    -------
    fractions: torch.Tensor
        ``(n,)`` mean mask value over the part of each patch's box inside
        the volume.
    """
    if sample_mask.ndim != 3:
        raise ValueError(
            f"sample_mask must be (d, h, w), got {tuple(sample_mask.shape)}"
        )
    k = samples_per_axis
    offsets = (torch.arange(k, dtype=torch.float32) + 0.5) / k - 0.5  # cell centres
    offsets = offsets.to(positions.device) * patch_extent
    box = torch.stack(torch.meshgrid(offsets, offsets, offsets, indexing="ij"), -1)
    points = positions.float()[:, None] + box.reshape(-1, 3)  # (n, k^3, zyx)
    half = torch.tensor(volume_shape, device=positions.device, dtype=torch.float32) / 2
    grid = (points / half).flip(-1)  # grid_sample wants (x, y, z) in [-1, 1]
    mask = sample_mask.to(device=positions.device, dtype=torch.float32)
    values = torch.nn.functional.grid_sample(
        mask[None, None],
        grid[None, :, :, None],
        mode="bilinear",  # trilinear for 5D input
        padding_mode="border",
        align_corners=False,
    )[0, 0, :, :, 0]  # (n, k^3)
    inside = (grid.abs() <= 1).all(-1).float()
    return (values * inside).sum(-1) / inside.sum(-1).clamp(min=1)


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


def _cardinal_basis(u: torch.Tensor, n: int) -> torch.Tensor:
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
    position, as in MissAlignment. ``nodes`` is a plain tensor and may require grad:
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

    def __call__(self, projected_yx: torch.Tensor) -> torch.Tensor:
        # projected_yx: (n_points, n_tilts, 2) Å relative to the image centre
        h, w = self.image_shape
        gh, gw = self.nodes.shape[-2:]
        v = (projected_yx[..., 0] + h / 2) / h
        u = (projected_yx[..., 1] + w / 2) / w
        by = _cardinal_basis(v, gh)  # (p, t, gh)
        bx = _cardinal_basis(u, gw)  # (p, t, gw)
        nodes = self.nodes.to(projected_yx.dtype)
        # movement[p, t, c] = sum_ij by[p,t,i] bx[p,t,j] nodes[t,c,i,j]
        movement_xy = torch.einsum("pti,ptj,tcij->ptc", by, bx, nodes)
        shifts = -movement_xy.flip(-1)  # (x, y) movement -> (y, x) shift
        if self.base is not None:
            shifts = shifts + self.base(projected_yx)
        return shifts


def zero_tilt_index(tilt_series: TiltSeries) -> int:
    return int(tilt_series.tilt_angles.abs().argmin())


def _projection_2x3(tilt_series: TiltSeries) -> torch.Tensor:
    """``(n_tilts, 2, 3)`` stage-space (z, y, x) -> detector (y, x) rotation."""
    return tilt_series.projection_matrices[:, 1:3, :3]


def recentre(tilt_series: TiltSeries, translations_before: torch.Tensor) -> None:
    """Undo the in-plane drift of the zero tilt after a global optimisation.

    MissAlignment (``optimize_global``) finds the stage-space shift with no z
    component whose projection in the zero tilt equals that tilt's change in
    translation, and subtracts its projection from every tilt. This leaves the
    alignment physically unchanged (a 3D shift of the specimen) while pinning
    the zero tilt. Here the 2x2 system is solved exactly in the series' own
    projection geometry; upstream approximates the zero-tilt projection by the
    in-plane rotation alone, which differs by cos(zero-tilt angle).
    """
    z = zero_tilt_index(tilt_series)
    delta = (tilt_series.sample_translations[z] - translations_before[z]).detach()
    p = _projection_2x3(tilt_series).detach()
    shift_yx = torch.linalg.solve(p[z, :, 1:3], delta)  # stage (y, x), z = 0
    tilt_series.sample_translations = (
        tilt_series.sample_translations.detach() - p[:, :, 1:3] @ shift_yx
    )


def alignment_error(
    tilt_series: TiltSeries, reference: TiltSeries
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tilt translation error, with the 3D-shift gauge removed.

    A rigid 3D shift of the sample projects to a per-tilt translation pattern
    that leaves every reconstruction unchanged up to that shift, so it is not
    an alignment error. The difference in ``sample_translations`` is fitted
    with the projection of one 3D shift (least squares) and only the residual
    is reported.

    Parameters
    ----------
    tilt_series: TiltSeries
        The alignment to assess.
    reference: TiltSeries
        The reference alignment, with the same tilts.

    Returns
    -------
    rms: torch.Tensor
        0-dim RMS residual over tilts, in Å.
    per_tilt: torch.Tensor
        ``(n_tilts,)`` residual magnitude per tilt, in Å.
    """
    # float64 on the CPU: MPS has no float64
    diff = tilt_series.sample_translations - reference.sample_translations
    diff = diff.detach().cpu()
    p = _projection_2x3(reference).detach().cpu().double()
    a = p.reshape(-1, 3)  # (2 n_tilts, 3)
    shift = torch.linalg.lstsq(a, diff.double().reshape(-1, 1)).solution
    residual = (diff.double().reshape(-1, 1) - a @ shift).reshape(-1, 2)
    per_tilt = residual.norm(dim=-1)
    device = tilt_series.sample_translations.device
    return per_tilt.pow(2).mean().sqrt().float().to(device), per_tilt.float().to(device)
