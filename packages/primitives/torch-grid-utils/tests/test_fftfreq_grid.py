import pytest
import torch

from torch_grid_utils import (
    fftfreq_grid,
    fftfreq_norm,
    fftfreq_shell_centers,
    fftfreq_to_dft_coordinates,
    transform_fftfreq_grid,
)


def test_fftfreq_grid_2d_basic():
    grid = fftfreq_grid(
        image_shape=(4, 4),
        rfft=False,
    )
    assert tuple(grid.shape) == (4, 4, 2)  # (image_h, image_w, freq_hw)
    expected = torch.tensor(
        [
            [[0.0000, 0.0000], [0.0000, 0.2500], [0.0000, -0.5000], [0.0000, -0.2500]],
            [[0.2500, 0.0000], [0.2500, 0.2500], [0.2500, -0.5000], [0.2500, -0.2500]],
            [
                [-0.5000, 0.0000],
                [-0.5000, 0.2500],
                [-0.5000, -0.5000],
                [-0.5000, -0.2500],
            ],
            [
                [-0.2500, 0.0000],
                [-0.2500, 0.2500],
                [-0.2500, -0.5000],
                [-0.2500, -0.2500],
            ],
        ]
    )
    assert torch.allclose(grid, expected)


def test_fftfreq_grid_2d_rfft():
    grid = fftfreq_grid(
        image_shape=(4, 4),
        rfft=True,
    )
    assert tuple(grid.shape) == (4, 3, 2)  # (image_h, image_w_rfft, freq_hw)
    expected = torch.tensor(
        [
            [[0.0000, 0.0000], [0.0000, 0.2500], [0.0000, 0.5000]],
            [[0.2500, 0.0000], [0.2500, 0.2500], [0.2500, 0.5000]],
            [[-0.5000, 0.0000], [-0.5000, 0.2500], [-0.5000, 0.5000]],
            [[-0.2500, 0.0000], [-0.2500, 0.2500], [-0.2500, 0.5000]],
        ]
    )
    assert torch.allclose(grid, expected)


def test_fftfreq_grid_2d_with_spacing():
    grid = fftfreq_grid(
        image_shape=(4, 4),
        rfft=False,
        spacing=2,
    )
    assert tuple(grid.shape) == (4, 4, 2)  # (image_h, image_w, freq_hw)
    expected = torch.tensor(
        [
            [[0.0000, 0.0000], [0.0000, 0.1250], [0.0000, -0.2500], [0.0000, -0.1250]],
            [[0.1250, 0.0000], [0.1250, 0.1250], [0.1250, -0.2500], [0.1250, -0.1250]],
            [
                [-0.2500, 0.0000],
                [-0.2500, 0.1250],
                [-0.2500, -0.2500],
                [-0.2500, -0.1250],
            ],
            [
                [-0.1250, 0.0000],
                [-0.1250, 0.1250],
                [-0.1250, -0.2500],
                [-0.1250, -0.1250],
            ],
        ]
    )
    assert torch.allclose(grid, expected)


def test_fftfreq_norm_2d():
    grid = fftfreq_norm(
        image_shape=(4, 4),
        rfft=False,
    )
    assert tuple(grid.shape) == (4, 4)  # (image_h, image_w, freq_hw)
    expected = torch.tensor(
        [
            [0.0000, 0.2500, 0.5000, 0.2500],
            [0.2500, 0.3536, 0.5590, 0.3536],
            [0.5000, 0.5590, 0.7071, 0.5590],
            [0.2500, 0.3536, 0.5590, 0.3536],
        ]
    )
    assert torch.allclose(grid, expected, atol=1e-4)


def test_fftfreq_grid_2d_with_fftshift():
    grid = fftfreq_grid(
        image_shape=(4, 4),
        rfft=False,
        fftshift=True,
    )
    assert tuple(grid.shape) == (4, 4, 2)
    expected = torch.tensor(
        [
            [
                [-0.5000, -0.5000],
                [-0.5000, -0.2500],
                [-0.5000, 0.0000],
                [-0.5000, 0.2500],
            ],
            [
                [-0.2500, -0.5000],
                [-0.2500, -0.2500],
                [-0.2500, 0.0000],
                [-0.2500, 0.2500],
            ],
            [[0.0000, -0.5000], [0.0000, -0.2500], [0.0000, 0.0000], [0.0000, 0.2500]],
            [[0.2500, -0.5000], [0.2500, -0.2500], [0.2500, 0.0000], [0.2500, 0.2500]],
        ]
    )
    assert torch.allclose(grid, expected, atol=1e-4)


def test_fftfreq_grid_3d_rfft():
    grid = fftfreq_grid(
        image_shape=(4, 4, 4),
        rfft=True,
    )
    assert tuple(grid.shape) == (
        4,
        4,
        3,
        3,
    )  # (image_d, image_h, image_w_rfft, freq_dhw)
    expected = torch.tensor(
        [
            [
                [
                    [0.0000, 0.0000, 0.0000],
                    [0.0000, 0.0000, 0.2500],
                    [0.0000, 0.0000, 0.5000],
                ],
                [
                    [0.0000, 0.2500, 0.0000],
                    [0.0000, 0.2500, 0.2500],
                    [0.0000, 0.2500, 0.5000],
                ],
                [
                    [0.0000, -0.5000, 0.0000],
                    [0.0000, -0.5000, 0.2500],
                    [0.0000, -0.5000, 0.5000],
                ],
                [
                    [0.0000, -0.2500, 0.0000],
                    [0.0000, -0.2500, 0.2500],
                    [0.0000, -0.2500, 0.5000],
                ],
            ],
            [
                [
                    [0.2500, 0.0000, 0.0000],
                    [0.2500, 0.0000, 0.2500],
                    [0.2500, 0.0000, 0.5000],
                ],
                [
                    [0.2500, 0.2500, 0.0000],
                    [0.2500, 0.2500, 0.2500],
                    [0.2500, 0.2500, 0.5000],
                ],
                [
                    [0.2500, -0.5000, 0.0000],
                    [0.2500, -0.5000, 0.2500],
                    [0.2500, -0.5000, 0.5000],
                ],
                [
                    [0.2500, -0.2500, 0.0000],
                    [0.2500, -0.2500, 0.2500],
                    [0.2500, -0.2500, 0.5000],
                ],
            ],
            [
                [
                    [-0.5000, 0.0000, 0.0000],
                    [-0.5000, 0.0000, 0.2500],
                    [-0.5000, 0.0000, 0.5000],
                ],
                [
                    [-0.5000, 0.2500, 0.0000],
                    [-0.5000, 0.2500, 0.2500],
                    [-0.5000, 0.2500, 0.5000],
                ],
                [
                    [-0.5000, -0.5000, 0.0000],
                    [-0.5000, -0.5000, 0.2500],
                    [-0.5000, -0.5000, 0.5000],
                ],
                [
                    [-0.5000, -0.2500, 0.0000],
                    [-0.5000, -0.2500, 0.2500],
                    [-0.5000, -0.2500, 0.5000],
                ],
            ],
            [
                [
                    [-0.2500, 0.0000, 0.0000],
                    [-0.2500, 0.0000, 0.2500],
                    [-0.2500, 0.0000, 0.5000],
                ],
                [
                    [-0.2500, 0.2500, 0.0000],
                    [-0.2500, 0.2500, 0.2500],
                    [-0.2500, 0.2500, 0.5000],
                ],
                [
                    [-0.2500, -0.5000, 0.0000],
                    [-0.2500, -0.5000, 0.2500],
                    [-0.2500, -0.5000, 0.5000],
                ],
                [
                    [-0.2500, -0.2500, 0.0000],
                    [-0.2500, -0.2500, 0.2500],
                    [-0.2500, -0.2500, 0.5000],
                ],
            ],
        ]
    )
    assert torch.allclose(grid, expected)


@pytest.mark.parametrize("fftshift", [False, True])
def test_transform_fftfreq_grid(fftshift):
    """When positions x move to A x, frequencies k move to A^-T k.

    That keeps the phases k . x the same, which is what is checked here.
    """
    matrix = torch.tensor([[1.1, 0.3], [-0.2, 0.9]])
    grid = fftfreq_grid(image_shape=(4, 5), rfft=False, fftshift=fftshift)
    transformed = transform_fftfreq_grid(grid, real_space_matrix=matrix)

    positions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, -3.0]])
    phases = grid @ positions.mT
    torch.testing.assert_close(transformed @ (positions @ matrix.mT).mT, phases)


@pytest.mark.parametrize("n", [1, 20, 21])
def test_fftfreq_shell_centers_match_rfftfreq(n):
    """Shells are 1 / n apart and end at the highest sampled frequency (n // 2) / n."""
    centers = fftfreq_shell_centers(n)
    assert centers.shape == (n // 2 + 1,)
    assert torch.allclose(centers, torch.fft.rfftfreq(n), atol=1e-7)
    assert torch.allclose(centers[-1], torch.fft.fftfreq(n).abs().max())


@pytest.mark.parametrize("w", [20, 21])
@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize("fftshift", [True, False])
def test_fftfreq_grid_1d(w, rfft, fftshift):
    """1D grids are (w, 1), matching the (*image_shape, ndim) layout of 2D/3D."""
    grid = fftfreq_grid((w,), rfft=rfft, fftshift=fftshift, spacing=2.0)
    expected = torch.fft.rfftfreq(w, d=2.0) if rfft else torch.fft.fftfreq(w, d=2.0)
    if fftshift and not rfft:
        expected = torch.fft.fftshift(expected)
    assert grid.shape == (expected.shape[0], 1)
    torch.testing.assert_close(grid[..., 0], expected)
    torch.testing.assert_close(
        fftfreq_norm((w,), rfft=rfft, fftshift=fftshift, spacing=2.0),
        expected.abs(),
    )


@pytest.mark.parametrize(
    ("image_shape", "rfft", "fftshift", "anisotropic"),
    [
        ((7,), False, True, True),
        ((2, 1), True, True, False),
        ((20, 21), True, False, True),
        ((21, 20), False, False, False),
        ((5, 20, 21), False, True, True),
    ],
)
def test_fftfreq_norm_is_norm_of_fftfreq_grid(image_shape, rfft, fftshift, anisotropic):
    spacing = (1.5, 2.0, 0.7)[: len(image_shape)] if anisotropic else 1.3
    grid = fftfreq_grid(image_shape, rfft=rfft, fftshift=fftshift, spacing=spacing)
    norm = fftfreq_norm(image_shape, rfft=rfft, fftshift=fftshift, spacing=spacing)
    assert norm.shape == grid.shape[:-1]
    torch.testing.assert_close(norm, torch.linalg.vector_norm(grid, dim=-1))


@pytest.mark.parametrize("function", [fftfreq_grid, fftfreq_norm])
def test_fftfreq_grids_reject_more_than_3_dimensions(function):
    with pytest.raises(NotImplementedError, match="1D, 2D and 3D"):
        function((4, 4, 4, 4), rfft=False)


@pytest.mark.parametrize("image_shape", [(20,), (20, 21), (21, 20), (5, 20, 21)])
@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize("fftshift", [True, False])
def test_fftfreq_to_dft_coordinates_round_trips_sample_indices(
    image_shape, rfft, fftshift
):
    """Every DFT sample's frequency maps back to its own array index."""
    grid = fftfreq_grid(image_shape, rfft=rfft, fftshift=fftshift)
    coordinates = fftfreq_to_dft_coordinates(
        grid, image_shape, rfft=rfft, fftshift=fftshift
    )
    dft_shape = grid.shape[:-1]
    indices = torch.stack(
        torch.meshgrid(*[torch.arange(n) for n in dft_shape], indexing="ij"), dim=-1
    ).float()
    torch.testing.assert_close(coordinates, indices, atol=1e-4, rtol=0)


@pytest.mark.parametrize("n", [254, 255])
def test_fftfreq_to_dft_coordinates_unshifted_wraps_negative_frequencies(n):
    """Negative frequencies sit at the end; (n - 1, n) is between n - 1 and 0."""
    frequencies = torch.tensor([[-0.5 / n], [0.0], [2.0 / n], [-1.0 / n]])
    coordinates = fftfreq_to_dft_coordinates(frequencies, (n,), rfft=False)
    expected = torch.tensor([[n - 0.5], [0.0], [2.0], [n - 1.0]])
    torch.testing.assert_close(coordinates, expected)


@pytest.mark.parametrize("fftshift", [True, False])
def test_fftfreq_to_dft_coordinates_rfft_dimension_is_not_wrapped(fftshift):
    """The rfft dimension starts at DC with or without fftshift."""
    frequencies = torch.tensor([[0.0, 0.25], [0.0, 0.5]])
    coordinates = fftfreq_to_dft_coordinates(
        frequencies, (20, 20), rfft=True, fftshift=fftshift
    )
    dc_row = 10 if fftshift else 0
    expected = torch.tensor([[dc_row, 5.0], [dc_row, 10.0]])
    torch.testing.assert_close(coordinates, expected)
