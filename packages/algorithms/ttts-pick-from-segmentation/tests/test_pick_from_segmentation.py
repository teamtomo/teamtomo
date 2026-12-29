import math
from dataclasses import replace

import pytest
import torch
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from torch_cryo_image_models import TiltSeries
from torch_segment_tomogram import list_features

from ttts_pick_from_segmentation import (
    PICKERS,
    Picker,
    Picks,
    orient_to_density,
    orient_to_surface,
    pick_from_segmentation,
)
from ttts_pick_from_segmentation._filaments import pick_along_curves
from ttts_pick_from_segmentation._surfaces import pick_surface

SPACING = 10.0


def tilt_series(turn=(0.0, 0.0, 0.0), shift=(0.0, 0.0, 0.0), flip=False):
    """A tilt series whose tomogram is turned, shifted and mirrored on the stage."""
    stage2tomo = torch.eye(4)
    stage2tomo[:3, :3] = torch.from_numpy(
        Rotation.from_euler("xyz", turn, degrees=True).as_matrix()
    )
    if flip:
        stage2tomo[0] *= -1
    stage2tomo[:3, 3] = torch.tensor(shift)
    return TiltSeries(
        tilt_angles=torch.linspace(-60, 60, 7),
        tilt_axis_angle=torch.tensor(85.0),
        sample_translations=torch.randn(7, 2) * 50,
        stage2tomo=stage2tomo,
        pixel_spacing=2.0,
    )


def grid(shape):
    """zyx Angstroms of each voxel from the centre."""
    axes = [(torch.arange(s) - s // 2) * SPACING for s in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def balls(shape, centres, radius):
    distance = (grid(shape)[None] - centres[:, None, None, None]).norm(dim=-1)
    return (radius + 5 - distance).div(10).clamp(0, 1).amax(dim=0)


def test_every_feature_has_a_picker():
    assert set(PICKERS) == set(list_features())


def test_touching_blobs_are_separated():
    truth = torch.tensor([[0.0, 0, 0], [0, 0, 250], [63, -204, -198], [5, 300, 13]])
    volume = balls((60, 100, 100), truth, 125.0)
    volume[5:8, 5:8, 5:8] = 1.0  # a speck
    picks = pick_from_segmentation(
        volume, tilt_series(), SPACING, "ribosome", diameter=250
    )
    assert len(picks) == 4
    distance, index = KDTree(truth).query(picks.positions)
    assert sorted(index) == [0, 1, 2, 3]
    assert distance.max() < 8
    assert picks.scores == pytest.approx(torch.ones(4), abs=0.12)


def test_highest_peaks_are_picked_below_half():
    truth = torch.tensor([[0.0, 0, 0], [103, -204, -198], [5, 200, 13]])
    heights = torch.tensor([0.3, 0.1, 0.05])
    distance = (grid((60, 60, 60))[None] - truth[:, None, None, None]).norm(dim=-1)
    peaks = heights[:, None, None, None] * torch.exp(-((distance / 40) ** 2) / 2)
    volume = peaks.sum(dim=0)
    picks = pick_from_segmentation(volume, tilt_series(), SPACING, "flagellar_motor")
    assert (picks.positions - truth).norm(dim=-1).max() < 2
    assert picks.scores == pytest.approx(heights, rel=0.05)
    assert picks.axes is None
    best = pick_from_segmentation(
        volume, tilt_series(), SPACING, "flagellar_motor", max_picks=1
    )
    assert torch.equal(best.positions, picks.positions[:1])


@pytest.fixture(scope="module")
def sphere():
    """A closed vesicle of 300 Angstroms radius."""
    distance = grid((80, 80, 80)).norm(dim=-1)
    return torch.exp(-(((distance - 300) / 20) ** 2) / 2)


def test_surface_is_covered_evenly_with_outward_normals(sphere):
    picks = pick_surface(sphere, SPACING, distance=80)
    radius = picks.positions.norm(dim=-1)
    assert (radius - 300).abs().max() < 12
    outwards = picks.positions / radius[:, None]
    assert (outwards * picks.axes).sum(dim=-1).min() > math.cos(math.radians(8))
    assert set(picks.groups.tolist()) == {0}

    tree = KDTree(picks.positions)
    assert tree.query(picks.positions, k=2)[0][:, 1].min() >= 80
    everywhere = torch.nn.functional.normalize(torch.randn(2000, 3), dim=-1) * 300
    assert tree.query(everywhere)[0].max() < 95

    lower = pick_surface(sphere, SPACING, distance=80, height=-100)
    assert lower.positions.norm(dim=-1).mean() == pytest.approx(200, abs=8)


def test_vesicles_are_closed_over_the_missing_wedge():
    points = grid((90, 130, 220))
    truth = [(torch.tensor([20.0, -100, -500]), 380.0), (torch.zeros(3) + 350, 300.0)]
    volume = torch.exp(-(((points[..., 1] - 620) / 20) ** 2) / 2)  # a flat membrane
    for centre, radius in truth:
        out = points - centre
        distance = out.norm(dim=-1)
        latitude = out[..., 0] / distance.clamp_min(1)
        # not quite round
        shell = radius * (1 + 0.05 * (out[..., 2] / distance.clamp_min(1)) ** 2)
        band = latitude.abs() < 0.75
        volume = volume.maximum(torch.exp(-(((distance - shell) / 20) ** 2) / 2) * band)
    shells = Picker("shell", {"distance": 70, "radii": (200, 600)})
    picks = pick_from_segmentation(volume, tilt_series(), SPACING, shells)
    assert len(picks.groups.unique()) == 2
    for group in range(2):
        chosen = picks.groups == group
        middle = picks.positions[chosen].mean(dim=0)
        centre, radius = min(truth, key=lambda t: float((t[0] - middle).norm()))
        out = picks.positions[chosen] - centre
        u = out / out.norm(dim=-1, keepdim=True)
        error = out.norm(dim=-1) - radius * (1 + 0.05 * u[:, 2] ** 2)
        assert error.square().mean().sqrt() < 12
        assert (u * picks.axes[chosen]).sum(dim=-1).min() > 0.95
        capped = u[:, 0].abs() > 0.8
        assert capped.sum() > 5
        assert picks.scores[chosen][capped].min() < 1


def test_open_folded_surface_keeps_one_side():
    z, y, x = grid((60, 80, 80)).unbind(-1)
    height = 150 * torch.sin(x / 120)  # steeper than 45 degrees
    slope = 150 / 120 * torch.cos(x / 120)
    distance = (z - height) / (1 + slope**2).sqrt()
    sheet = torch.exp(-((distance / 20) ** 2) / 2) * (y.abs() < 300)
    picks = pick_surface(sheet, SPACING, distance=60)
    tilt = -150 / 120 * torch.cos(picks.positions[:, 2] / 120)
    up = torch.stack([torch.ones_like(tilt), torch.zeros_like(tilt), tilt], dim=-1)
    side = (torch.nn.functional.normalize(up, dim=-1) * picks.axes).sum(dim=-1)
    assert len(picks) > 80
    assert side.abs().min() > 0.8
    assert side.sign().unique().numel() == 1


def test_particles_take_the_normal_of_the_membrane(sphere):
    surface = pick_surface(sphere, SPACING, distance=40)
    positions = torch.tensor([[400.0, 0, 0], [0, 210.0, 0], [0, 0, 0]])
    blobs = Picks(positions, None, torch.ones(3), torch.arange(3))
    oriented = orient_to_surface(blobs, surface, max_distance=120)
    assert len(oriented) == 2  # the middle is far from the membrane
    # each points from the membrane to its particle
    expected = torch.tensor([[1.0, 0, 0], [0, -1, 0]])
    assert (oriented.axes * expected).sum(dim=-1).min() > 0.98


def cell_edge(normal):
    """A dark membrane through the centre, with the brighter medium along `normal`."""
    height = grid((144, 144, 144)) @ torch.tensor(normal)
    membrane = torch.exp(-((height / 20) ** 2) / 2)
    return -3 * membrane - (height < 0).float(), membrane


@pytest.mark.parametrize(
    "normal", [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.48, -0.6, -0.64)]
)
def test_density_gives_normals_out_of_the_cell(normal):
    tomogram, _ = cell_edge(normal)
    tomogram = tomogram + 0.05 * torch.randn(tomogram.shape)
    picks = Picks(torch.zeros(1, 3), None, torch.ones(1), torch.arange(1))
    oriented, planarity = orient_to_density(picks, tomogram, SPACING)
    assert oriented.axes[0] @ torch.tensor(normal) > 0.99
    assert planarity.item() > 0.9
    assert (oriented.rotations()[0, :, 0] - oriented.axes[0]).abs().max() < 1e-5


def test_density_gives_the_side_of_a_segmented_membrane():
    tomogram, _ = cell_edge((1.0, 0.0, 0.0))
    _, membrane = cell_edge((0.8, 0.6, 0.0))
    picks = Picks(torch.zeros(1, 3), None, torch.ones(1), torch.arange(1))
    oriented, _ = orient_to_density(picks, tomogram, SPACING, membrane)
    assert oriented.axes[0] @ torch.tensor([0.8, 0.6, 0.0]) > 0.99
    # a segmentation without a membrane nearby is not used
    oriented, _ = orient_to_density(picks, tomogram, SPACING, 0 * membrane)
    assert oriented.axes[0, 0] > 0.99


def test_picks_stay_on_the_specimen_when_the_tomogram_is_levelled(sphere):
    before = tilt_series(turn=(4, -7, 20), shift=(80, -40, 15))
    after = before.copy()
    after.stage2tomo = tilt_series((-10, 3, 0), (-60, 5, 0), flip=True).stage2tomo
    picks = pick_from_segmentation(sphere, before, SPACING, "membrane")
    moved = picks.in_tomogram_of(after)
    assert (moved.positions - picks.positions).norm(dim=-1).median() > 50
    for part in (0, 100):  # the picks, and points along their axes
        old = before.project_points(picks.positions + part * picks.axes)
        new = after.project_points(moved.positions + part * moved.axes)
        assert (old - new).abs().max() < 0.01

    back = moved.in_tomogram_of(before)
    assert (back.positions - picks.positions).abs().max() < 0.01
    on_stage = picks.in_tomogram_of(tilt_series())
    assert torch.equal(on_stage.positions, picks.stage_positions)
    assert torch.equal(on_stage.axes, picks.stage_axes)

    # a surface in another frame still gives the right normals
    blobs = Picks(picks.positions[:5], None, torch.ones(5), torch.arange(5))
    blobs = replace(blobs, stage2tomo=picks.stage2tomo)
    oriented = orient_to_surface(blobs, moved, max_distance=50)
    assert (oriented.axes * picks.axes[:5]).sum(dim=-1).min() > 0.999


def test_picks_along_a_curve_are_even_and_tangent():
    angle = torch.linspace(0, math.pi / 2, 12)
    arc = 1000 * torch.stack([torch.zeros(12), angle.sin(), angle.cos()], -1)
    picks = pick_along_curves([arc, arc + 500], distance=80, tolerance=1.0)
    assert picks.groups.bincount().tolist() == [20, 20]
    first = picks.positions[:20]
    assert first.diff(dim=0).norm(dim=-1) == pytest.approx(80 * torch.ones(19), abs=0.5)
    assert first.norm(dim=-1) == pytest.approx(1000 * torch.ones(20), abs=3)
    radial = torch.nn.functional.normalize(first, dim=-1)
    assert (radial * picks.axes[:20]).sum(dim=-1).abs().max() < 0.02


def tube(points, direction, height=0.0):
    """A filled tube through the centre, `height` Angstroms up, and `along` it."""
    direction = torch.nn.functional.normalize(torch.tensor(direction), dim=0)
    offset = points - torch.tensor([height, 0.0, 0.0])
    along = offset @ direction
    away = (offset - along[..., None] * direction).norm(dim=-1)
    return (away < 90).float(), along, direction


def test_crossing_filaments_with_a_gap_stay_apart():
    points = grid((60, 110, 110))
    first, along, u = tube(points, [0.1, 0.15, 1.0], height=-90.0)
    first = first * (along.abs() > 80)  # a gap where the other touches it
    second, _, v = tube(points, [0.0, 1.0, 0.3], height=90.0)
    speck = balls(points.shape[:3], torch.tensor([[0.0, -400, -400]]), 100.0)
    volume = first.maximum(second).maximum(speck)
    picks = pick_from_segmentation(volume, tilt_series(), SPACING, "microtubule")
    assert set(picks.groups.tolist()) == {0, 1}
    for direction, height in ((u, -90.0), (v, 90.0)):
        on = (picks.axes @ direction).abs() > 0.97
        assert picks.groups[on].unique().numel() == 1
        position = picks.positions[on] - torch.tensor([height, 0.0, 0.0])
        along = position @ direction
        assert (position - along[:, None] * direction).norm(dim=-1).max() < 25
        assert along.max() - along.min() > 850
        steps = along.sort().values.diff()
        assert steps == pytest.approx(82 * torch.ones(len(steps)), abs=3)
    assert not pick_from_segmentation(speck, tilt_series(), SPACING, "microtubule")


def test_star_file_describes_the_axis(sphere):
    picks = pick_surface(sphere, SPACING, distance=150)
    rotations = picks.rotations()
    assert torch.linalg.det(rotations) == pytest.approx(torch.ones(len(picks)))
    assert (rotations[:, :, 0] - picks.axes).abs().max() < 1e-5
    table = picks.to_star("TS_01")
    tilt = torch.deg2rad(torch.tensor(table["rlnAngleTilt"].to_numpy())).float()
    psi = torch.deg2rad(torch.tensor(table["rlnAnglePsi"].to_numpy())).float()
    # the last column of RELION's Euler_angles2matrix: the particle's z axis, xyz
    x, y, z = -tilt.sin() * psi.cos(), tilt.sin() * psi.sin(), tilt.cos()
    axis = torch.stack([z, y, x], dim=-1)
    assert (axis * picks.axes).sum(dim=-1).min() > 0.999


def test_search_mask_is_a_ball_around_each_pick():
    positions = torch.tensor([[0.0, 3, 0], [0, 190, 0]])
    picks = Picks(positions, None, torch.ones(2), torch.arange(2))
    shape = (30, 40, 40)
    expected = (grid(shape)[None] - positions[:, None, None, None]).norm(dim=-1) <= 45
    assert torch.equal(picks.search_mask(shape, SPACING, 45), expected.any(dim=0))


def test_regions_and_unknown_features_are_refused():
    volume = torch.zeros(8, 8, 8)
    with pytest.raises(ValueError, match="mask for other picks"):
        pick_from_segmentation(volume, tilt_series(), SPACING, "nucleus")
    with pytest.raises(ValueError, match="unknown feature"):
        pick_from_segmentation(volume, tilt_series(), SPACING, "ribosomes")
