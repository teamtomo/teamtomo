"""Missing wedge geometry: Fourier masks and rotations of the voxel grid."""

import itertools

import torch
from torch_cryo_image_models import TiltSeries


@torch.no_grad()
def _edge_beams(tilt_series: TiltSeries) -> torch.Tensor:
    """Directions of the beam through the tomogram at the lowest and highest tilt.

    Parameters
    ----------
    tilt_series : TiltSeries
        Tilt series the tomogram was reconstructed with.

    Returns
    -------
    edge_beams : torch.Tensor
        `(2, 3)` zyx unit vectors in tomogram space.
    """
    angles = tilt_series.tilt_angles
    edges = torch.stack([angles.argmin(), angles.argmax()])
    scope2tomo = tilt_series.stage2tomo[:3, :3] @ tilt_series.scope2stage[edges, :3, :3]
    return scope2tomo[:, :, 0]  # the beam runs along z in the microscope


def _measured_mask(
    image_shape: tuple[int, int, int], edge_beams: torch.Tensor
) -> torch.Tensor:
    """Frequencies a tilt series measures, i.e. those outside the missing wedge.

    An image measures the plane of frequencies perpendicular to the beam. While the
    beam turns from one edge of the tilt range to the other, this plane sweeps over the
    frequencies which are on one side of it at first and on the other side at last.

    Parameters
    ----------
    image_shape : tuple[int, int, int]
        `(d, h, w)` shape of the volume.
    edge_beams : torch.Tensor
        `(..., 2, 3)` zyx unit vectors along the beam at both ends of the tilt range,
        in the frame of the volume.

    Returns
    -------
    mask : torch.Tensor
        `(..., d, h, w // 2 + 1)` boolean mask matching `torch.fft.rfftn`, on the
        device of `edge_beams`.
    """
    axes = [
        _fftfreq_with_both_nyquists(length, rfft=dim == 2, device=edge_beams.device)
        for dim, length in enumerate(image_shape)
    ]
    frequencies = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    first, last = torch.einsum(
        "dhwi, ...ei -> e...dhw", frequencies, edge_beams.to(frequencies)
    )
    on_plane = 1e-5 * torch.linalg.vector_norm(frequencies, dim=-1)
    missed = (torch.minimum(first, last) > on_plane) | (
        torch.maximum(first, last) < -on_plane
    )

    # the Nyquist frequency of an even length stands for both of its signs, which can
    # lie on opposite sides of an edge of the wedge: keep it only if both are measured,
    # so that masking a real volume gives a real volume
    for dim, length in zip((-3, -2, -1), image_shape, strict=True):
        if length % 2 == 0:
            missed, other_sign = missed.split([missed.shape[dim] - 1, 1], dim=dim)
            missed.narrow(dim, length // 2, 1).logical_or_(other_sign)
    return ~missed


def _fftfreq_with_both_nyquists(
    length: int, rfft: bool, device: torch.device
) -> torch.Tensor:
    """`fftfreq` or `rfftfreq`, with the other sign of the Nyquist frequency appended.

    Only even lengths have a Nyquist frequency; it is at `length // 2`.
    """
    fftfreq = torch.fft.rfftfreq if rfft else torch.fft.fftfreq
    frequencies = fftfreq(length, device=device)
    if length % 2 == 0:
        frequencies = torch.cat([frequencies, -frequencies[length // 2, None]])
    return frequencies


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
