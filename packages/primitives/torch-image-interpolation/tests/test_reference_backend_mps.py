"""The reference backend on Apple's MPS device.

Boolean-mask indexing of tens of millions of points fails on MPS ("index N is
out of bounds"), so the reference backend masks out-of-bounds points elementwise.
These tests run only where an MPS device is present.
"""

import math

import pytest
import torch
from _interpolation_cases import INSERT, INSERT_MODES

from torch_image_interpolation import sample_image_3d, use_backend

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an MPS device"
)


def _rotation_about_z(angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_sample_3d_many_rotated_grids():
    """64 rotations of a 96^3 grid (56,623,104 points), as an exhaustive search
    over orientations makes: this crashed on MPS with boolean-mask zeroing."""
    n, n_rotations = 96, 64
    torch.manual_seed(0)
    volume = torch.randn(n, n, n)
    rotations = torch.stack(
        [_rotation_about_z(a) for a in torch.linspace(0, math.pi, n_rotations).tolist()]
    )
    centre = n // 2
    axis = torch.arange(n, dtype=torch.float32) - centre
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)

    rotations_mps, grid_mps = rotations.to("mps"), grid.to("mps")
    coordinates = torch.einsum("rij,dhwj->rdhwi", rotations_mps, grid_mps) + centre
    with use_backend("reference"):
        samples = sample_image_3d(volume.to("mps"), coordinates)
    assert samples.shape == (n_rotations, n, n, n)

    # compare against the CPU on a few rotations
    some = [0, 21, 63]
    coordinates_cpu = torch.einsum("rij,dhwj->rdhwi", rotations[some], grid) + centre
    with use_backend("reference"):
        expected = sample_image_3d(volume, coordinates_cpu)
    torch.testing.assert_close(samples[some].cpu(), expected, atol=1e-5, rtol=1e-5)
    outside = ((coordinates_cpu < 0) | (coordinates_cpu > n - 1)).any(dim=-1)
    assert outside.any()
    assert (samples[some].cpu()[outside] == 0).all()


def _coordinates(ndim: int, shape: tuple[int, ...], n_points: int) -> torch.Tensor:
    """Random coordinates, about half of them outside the image."""
    upper = torch.tensor(shape, dtype=torch.float32)
    coordinates = torch.rand(n_points, ndim) * 2 * upper - upper / 2
    return coordinates[:, 0] if ndim == 1 else coordinates


SHAPES = {1: (33,), 2: (17, 19), 3: (9, 10, 11)}


# torch's grid_sample on MPS has no "border" padding in 2-D (used for 1-D too)
# and no nearest mode in 3-D, so 3-D trilinear is the only sampling that runs.
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("multichannel", [False, True], ids=["1ch", "3ch"])
def test_sample_3d_matches_cpu(dtype, multichannel):
    torch.manual_seed(0)
    image = torch.randn(((3,) if multichannel else ()) + SHAPES[3], dtype=dtype)
    coordinates = _coordinates(3, SHAPES[3], 100_000)
    with use_backend("reference"):
        expected = sample_image_3d(image, coordinates)
        got = sample_image_3d(image.to("mps"), coordinates.to("mps"))
    torch.testing.assert_close(got.cpu(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("multichannel", [False, True], ids=["1ch", "3ch"])
def test_insert_matches_cpu(ndim, multichannel):
    torch.manual_seed(ndim)
    shape = ((3,) if multichannel else ()) + SHAPES[ndim]
    coordinates = _coordinates(ndim, SHAPES[ndim], 100_000)
    values = torch.randn((100_000,) + ((3,) if multichannel else ()))
    for mode in INSERT_MODES[ndim]:
        with use_backend("reference"):
            image, weights = INSERT[ndim](
                values, coordinates, torch.zeros(shape), interpolation=mode
            )
            image_mps, weights_mps = INSERT[ndim](
                values.to("mps"),
                coordinates.to("mps"),
                torch.zeros(shape, device="mps"),
                interpolation=mode,
            )
        # accumulation order differs between devices
        torch.testing.assert_close(image_mps.cpu(), image, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(weights_mps.cpu(), weights, atol=1e-3, rtol=1e-4)
