import pytest
import torch
from torch_cryo_image_models import MovementGrid, TiltSeries, extract_particle_images
from torch_ctf import CTF

from ttts_reference_based_tilt_series_alignment import (
    refine_image_movement,
    score_image_shifts,
)

PIXEL, SIZE, BOX, SIGMA = 5.0, 256, 48, 12.0  # Å, px, px, Å
EXTENT = (SIZE * PIXEL, SIZE * PIXEL)


def spots(yx):
    """`(t, h, w)` images with a Gaussian at each of `(n, t, 2)` positions in Å."""
    axis = (torch.arange(SIZE) - SIZE // 2) * PIXEL
    y, x = (
        torch.exp(-((axis - yx[..., i, None]) ** 2) / (2 * SIGMA**2)) for i in (0, 1)
    )
    return torch.einsum("nty,ntx->tyx", y, x)


@pytest.fixture(scope="module")
def data():
    """Spots in tilt images that a 3x3 movement was applied to, with noise."""
    torch.manual_seed(0)
    n_tilts = 5
    aligned = TiltSeries(
        torch.linspace(-40, 40, n_tilts), 3.0, torch.randn(n_tilts, 2) * 10,
        # in focus and all amplitude contrast: a CTF of -1
        ctf=CTF(torch.zeros(n_tilts), 300.0, 2.7, 1.0, 0.0),
    )  # fmt: skip
    lattice = torch.cartesian_prod(*[torch.linspace(-420, 420, 7)] * 2)
    positions = torch.cat([torch.randn(len(lattice), 1) * 60, lattice], dim=1)
    moved = aligned.copy()
    moved.local_shifts_2d = MovementGrid(torch.randn(n_tilts, 2, 3, 3) * 5, EXTENT)
    images = -spots(moved.project_points(positions))
    return aligned, moved, positions, images + 0.3 * torch.randn_like(images)


def scores(images, tilt_series, positions):
    """Shift scores of images extracted with an alignment, against a perfect spot."""
    found = extract_particle_images(
        images, tilt_series, positions, BOX, 15.0, PIXEL, low_resolution=1e9
    )
    spot = spots(torch.zeros(1, 1, 2))[0]
    lo = (SIZE - BOX) // 2
    spot = torch.fft.ifftshift(spot[lo : lo + BOX, lo : lo + BOX])
    full = torch.fft.rfftn(spot) / BOX
    k = torch.fft.fftfreq(found.box, 1 / found.box).long() % BOX
    predicted = full[k][:, : found.box // 2 + 1] * found.transfer
    return score_image_shifts(found, predicted, torch.full((5,), 1 / 0.3**2))


def error(found, truth, positions):
    """Rms distance in Å between where two alignments project positions."""
    apart = found.project_points(positions) - truth.project_points(positions)
    return apart.square().sum(-1).mean().sqrt()


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_refinement_recovers_the_movement(data, device):
    if device != "cpu" and not getattr(torch, device).is_available():
        pytest.skip(f"no {device} device")
    aligned, moved, positions, images = data
    assert error(aligned, moved, positions) > 4
    shift_scores = scores(images, aligned, positions)
    there = aligned.copy()
    there.to(device)
    refined = refine_image_movement(
        there, positions.to(device), shift_scores.to(device), EXTENT
    )
    refined.to("cpu")
    refined.local_shifts_2d.nodes = refined.local_shifts_2d.nodes.cpu()
    assert error(refined, moved, positions) < 1.0
    assert aligned.local_shifts_2d is None

    whole = refine_image_movement(
        aligned, positions, shift_scores, EXTENT, grid_shape=(1, 1)
    )
    shift = whole.project_points(positions) - aligned.project_points(positions)
    assert (shift - shift[:1]).abs().max() < 1e-3
    best = (moved.project_points(positions) - aligned.project_points(positions)).mean(0)
    assert (shift[0] - best).abs().max() < 1.0


def test_refinement_adds_to_the_movement_already_there(data):
    aligned, moved, positions, images = data
    halfway = aligned.copy()
    nodes = moved.local_shifts_2d.nodes / 2
    halfway.local_shifts_2d = MovementGrid(nodes, EXTENT)
    refined = refine_image_movement(
        halfway, positions, scores(images, halfway, positions), EXTENT
    )
    assert error(halfway, moved, positions) > 2
    assert error(refined, moved, positions) < 1.0


def test_tilt_scale_weights_the_scores(data):
    aligned, _, positions, images = data
    found = extract_particle_images(images, aligned, positions[:2], BOX, 15.0, PIXEL)
    predicted = torch.randn_like(found.dft)
    one = score_image_shifts(found, predicted, torch.ones(5), radius=3)
    scaled = score_image_shifts(found, predicted, torch.arange(5.0), radius=3)
    assert one.shape == (2, 5, 7, 7)
    assert torch.allclose(scaled, one * torch.arange(5.0)[:, None, None])
