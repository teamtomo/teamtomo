"""Missing wedge geometry: Fourier masks and rotations of the voxel grid."""

import itertools

import torch
from torch_grid_utils import fftfreq_grid


def _measured_mask(
    image_shape: tuple[int, int, int],
    tilt_range: tuple[float, float],
    rotation_matrix: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Frequencies a tilt series measures, i.e. those outside the missing wedge.

    A tilt by `angle` degrees around the y axis measures the frequencies with
    `kz / kx = tan(angle)`, so the mask holds every direction between the first and
    the last tilt.

    Parameters
    ----------
    image_shape : tuple[int, int, int]
        `(d, h, w)` shape of the volume.
    tilt_range : tuple[float, float]
        Lowest and highest tilt angle in degrees, around the y axis of the volume.
    rotation_matrix : torch.Tensor | None
        `(3, 3)` zyx rotation the volume has been rotated by. The mask is evaluated
        in the rotated frame rather than resampled.
    device : torch.device | None
        Device of the mask.

    Returns
    -------
    mask : torch.Tensor
        `(d, h, w // 2 + 1)` boolean mask matching `torch.fft.rfftn`.
    """
    low, high = tilt_range
    frequencies = fftfreq_grid(image_shape=image_shape, rfft=False, device=device)
    if rotation_matrix is not None:
        frequencies = frequencies @ rotation_matrix.to(frequencies)
    kz, _, kx = frequencies.unbind(-1)
    # a direction and its opposite are the same line: fold angles into [-90, 90)
    angles = torch.rad2deg(torch.atan2(kz, kx))
    angles = torch.remainder(angles + 90, 180) - 90
    tolerance = 1e-3
    measured = (angles >= low - tolerance) & (angles <= high + tolerance)
    measured |= (kz == 0) & (kx == 0)  # the tilt axis is in every tilt

    # the Nyquist frequency of an even length stands for both of its signs, which
    # lie on opposite sides of an asymmetric tilt range: keep it only if both are
    # measured, so that masking a real volume gives a real volume
    opposite = torch.roll(measured.flip((0, 1, 2)), shifts=(1, 1, 1), dims=(0, 1, 2))
    return (measured & opposite)[..., : image_shape[-1] // 2 + 1]


def _apply_fourier_filter(
    volumes: torch.Tensor, fourier_filter: torch.Tensor
) -> torch.Tensor:
    """Multiply the rfft of `(..., d, h, w)` volumes by a real filter or a mask."""
    dft = torch.fft.rfftn(volumes, dim=(-3, -2, -1)) * fourier_filter
    return torch.fft.irfftn(dft, s=volumes.shape[-3:], dim=(-3, -2, -1))


def _wedge_filling_rotations() -> torch.Tensor:
    """The 20 rotations of a cube which move measured frequencies into the wedge.

    The 4 rotations which are left out (the identity and half turns around z, y and
    x) keep a wedge around z in place, or swap its two sides.

    Returns
    -------
    rotation_matrices : torch.Tensor
        `(20, 3, 3)` zyx rotation matrices, with entries -1, 0 and 1.
    """
    rotations = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = torch.zeros((3, 3))
            for row, (column, sign) in enumerate(zip(permutation, signs, strict=True)):
                matrix[row, column] = sign
            is_diagonal = permutation == (0, 1, 2)
            if torch.linalg.det(matrix) > 0 and not is_diagonal:
                rotations.append(matrix)
    return torch.stack(rotations)


def _rotate_cube(volume: torch.Tensor, rotation_matrix: torch.Tensor) -> torch.Tensor:
    """Rotate `(..., n, n, n)` volumes by a rotation of the cube, without resampling.

    The volume turns around its geometric centre, which for even lengths is half a
    voxel from the DFT centre. That only changes phases, so Fourier masks still apply.
    """
    columns = rotation_matrix.abs().argmax(dim=1).tolist()
    signs = rotation_matrix.sum(dim=1).tolist()
    batch_dims = range(volume.ndim - 3)
    rotated = volume.permute(*batch_dims, *(column - 3 for column in columns))
    return rotated.flip([axis - 3 for axis, sign in enumerate(signs) if sign < 0])
