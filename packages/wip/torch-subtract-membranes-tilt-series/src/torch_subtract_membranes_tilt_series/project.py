"""Real-space projection of values at voxel centres into tilt images."""

import torch
from torch_cryo_image_models import TiltSeries


def voxel_projection_matrices(
    tilt_series: TiltSeries,
    volume_shape: tuple[int, int, int],
    pixel_spacing: float,
) -> torch.Tensor:
    """`(t, 2, 4)` affine maps from zyx voxel indices to yx pixel coordinates.

    Voxel indices are relative to the volume origin and pixel coordinates to
    the image origin, with the centres at `shape // 2` as in
    torch-reconstruct-tomogram. Global alignment only: `local_shifts` and
    `local_shifts_2d` of the tilt series are not applied.
    """
    device = tilt_series.tilt_angles.device
    centre = torch.tensor(volume_shape, device=device, dtype=torch.float32) // 2
    voxel2angstrom = torch.eye(4, device=device)
    voxel2angstrom[:3, :3] *= pixel_spacing
    voxel2angstrom[:3, 3] = -centre * pixel_spacing
    m = tilt_series.projection_matrices @ tilt_series.tomo2stage @ voxel2angstrom
    return m[:, 1:3, :] / pixel_spacing  # (t, 2, 4), pixels relative to centre


def project_voxels(
    values: torch.Tensor,
    voxels: torch.Tensor,
    matrices: torch.Tensor,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """Sum values at voxel centres along each projection direction.

    Each voxel is splatted into the tilt image with bilinear weights. The
    result is differentiable with respect to `values`.

    Parameters
    ----------
    values: torch.Tensor
        `(n, )` values at the voxels.
    voxels: torch.Tensor
        `(n, 3)` zyx voxel indices.
    matrices: torch.Tensor
        `(t, 2, 4)` maps from `voxel_projection_matrices`.
    image_shape: tuple[int, int]
        `(h, w)` of the tilt images.

    Returns
    -------
    projections: torch.Tensor
        `(t, h, w)` projected images.
    """
    return _Project.apply(values, voxels, matrices, image_shape)


def _bilinear_corners(voxels, matrix, image_shape):
    """Flat pixel index and bilinear weight of each voxel's 4 corners in one tilt."""
    h, w = image_shape
    zyxw = torch.cat([voxels.float(), torch.ones_like(voxels[:, :1])], dim=-1)
    centre = torch.tensor([h // 2, w // 2], device=voxels.device)
    yx = zyxw @ matrix.T + centre
    y0, x0 = yx.floor().long().unbind(-1)
    fy, fx = (yx - yx.floor()).unbind(-1)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            y, x = y0 + dy, x0 + dx
            inside = (y >= 0) & (y < h) & (x >= 0) & (x < w)
            yield (y * w + x).clamp(0, h * w - 1), wy * wx * inside


class _Project(torch.autograd.Function):
    """Linear splatting; the backward gathers instead of saving the corners."""

    @staticmethod
    def forward(ctx, values, voxels, matrices, image_shape):  # type: ignore[override]
        h, w = image_shape
        out = values.new_zeros(matrices.shape[0], h * w)
        for t in range(matrices.shape[0]):
            for idx, weight in _bilinear_corners(voxels, matrices[t], image_shape):
                out[t].index_add_(0, idx, values * weight)
        ctx.save_for_backward(voxels, matrices)
        ctx.image_shape = image_shape
        return out.view(-1, h, w)

    @staticmethod
    def backward(ctx, grad_output):  # type: ignore[override]
        voxels, matrices = ctx.saved_tensors
        grad = grad_output.new_zeros(len(voxels))
        flat = grad_output.reshape(matrices.shape[0], -1)
        for t in range(matrices.shape[0]):
            for idx, weight in _bilinear_corners(voxels, matrices[t], ctx.image_shape):
                grad += flat[t][idx] * weight
        return grad, None, None, None
