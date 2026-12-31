import pytest
import torch
from torch_cryo_image_models import Exposure, TiltSeries, extract_particle_images
from torch_ctf import CTF
from torch_fourier_slice import project_3d_to_2d
from torch_grid_utils import coordinate_grid
from torch_so3 import point_group_operators, uniform_grid_with_max_error

from ttts_refine_particle_poses import (
    levels_for,
    local_rotations,
    offset_grid,
    prepare_reference,
    refine_poses_gradient,
    relax_symmetry,
    rotation_from_vector,
    search_poses_branch_and_bound,
    search_poses_global,
    search_poses_local,
    search_poses_multistart,
    tilt_scale_terms,
)

BOX, PIXEL, RESOLUTION = 32, 10.0, 25.0
LEVELS = ((6, 10, 40), (3, 5, 10), (1.5, 2.5, 5), (1, 1, 2))  # degrees, Å, Å


class Simulation:
    """Particles at known poses in tilt images with CTF, dose, scale and noise."""

    def __init__(self, size=256, n=9, n_tilts=13, patch=96):
        torch.manual_seed(0)
        exposures = [
            Exposure(
                pixel_spacing=PIXEL,
                n_frames=1,
                dose_per_frame=3.0,
                pre_exposure=dose,
            )
            for dose in torch.linspace(0, 100, n_tilts).tolist()
        ]
        self.tilt_series = TiltSeries(
            torch.linspace(-60, 60, n_tilts), 0.0, torch.randn(n_tilts, 2) * 20,
            ctf=CTF(torch.full((n_tilts,), 2.5), 300.0, 2.7, 0.07, 0.0),
            exposures=exposures,
        )  # fmt: skip
        self.volume = 4 * blobs(BOX)
        self.scale = torch.linspace(0.5, 1.5, n_tilts)
        centres = torch.cartesian_prod(torch.arange(3), torch.arange(3)) - 1
        positions = torch.cat([torch.randn(n, 1) * 200, centres * 600.0], dim=1)
        self.positions = positions + torch.randn(n, 3) * 20
        self.rotations = rotation_from_vector(torch.randn(n, 3) * 70)

        images = torch.zeros(n_tilts, size, size)
        empty = extract_particle_images(
            images, self.tilt_series, self.positions, patch, 2 * PIXEL, PIXEL,
            low_resolution=1e9,
        )  # fmt: skip
        big = torch.nn.functional.pad(self.volume, [(patch - BOX) // 2] * 6)
        yx = self.tilt_series.project_points(self.positions) / PIXEL + size // 2
        corner = yx.round().long() - patch // 2
        for i in range(n):
            dft = torch.fft.rfftn(
                project_3d_to_2d(
                    big,
                    empty.projections @ self.rotations[i],
                    shifts_2d=yx[i] - yx[i].round(),
                ),
                dim=(-2, -1),
            )
            dft = dft * empty.transfer[i] * self.scale[:, None, None]
            patches = torch.fft.irfftn(dft, s=(patch, patch), dim=(-2, -1))
            for t, (y, x) in enumerate(corner[i].tolist()):
                images[t, y : y + patch, x : x + patch] += patches[t]
        self.images = images + torch.randn_like(images)
        self.reference = prepare_reference(self.volume)

    def extract(self, positions, resolution=RESOLUTION):
        return extract_particle_images(
            self.images, self.tilt_series, positions, BOX, resolution, PIXEL
        )

    def refine(self, positions, rotations):
        # twice per level: rotation and position errors compensate each other, so the
        # best pose on one grid need not be the one nearest the truth
        for angle, shift, radius in (level for level in LEVELS for _ in range(2)):
            poses = search_poses_local(
                self.extract(positions), self.reference, rotations, self.scale,
                local_rotations(2 * angle, angle), offset_grid(radius, shift),
            )  # fmt: skip
            positions, rotations = positions + poses.offsets, poses.rotations
        return positions, rotations

    def assert_found(self, positions, rotations, distance=2.0, angle=3.0):
        assert (positions - self.positions).norm(dim=-1).max() < distance
        assert angle_between(rotations, self.rotations).max() < angle


@pytest.fixture(scope="module")
def simulation():
    return Simulation()


def blobs(d):
    """An asymmetric, chiral density."""
    zyx = coordinate_grid((d,) * 3).float() - d // 2
    centres = torch.tensor([[0, 0, 0], [6, 0, 0], [0, 7, 0], [0, 7, 5], [-4, -5, 3.0]])
    return sum(torch.exp(-(zyx - c).square().sum(-1) / 8) for c in centres)


def angle_between(a, b):
    """Degrees `(n,)` between rotations."""
    trace = (a.mT @ b).diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.arccos(((trace - 1) / 2).clamp(-1, 1)))


def random_poses(simulation, distance, degrees):
    """Displaced positions and unrelated (`degrees` 90) or perturbed rotations."""
    n = len(simulation.positions)
    turn = rotation_from_vector(torch.randn(n, 3) * degrees)
    positions = simulation.positions + torch.randn(n, 3) * distance
    return positions, turn if degrees == 90 else turn @ simulation.rotations


def test_local_search_recovers_perturbed_poses(simulation):
    torch.manual_seed(2)
    simulation.assert_found(*simulation.refine(*random_poses(simulation, 15, 4)))


def test_gradient_ends_between_the_steps_of_a_grid(simulation):
    torch.manual_seed(6)
    positions, rotations = random_poses(simulation, 3, 1.5)
    search = (
        simulation.extract(positions),
        simulation.reference,
        rotations,
        simulation.scale,
    )
    refined = refine_poses_gradient(*search, steps=200)
    on_grid = search_poses_local(*search, local_rotations(3.0, 1.5), offset_grid(6, 3))
    assert (refined.scores >= on_grid.scores - 1e-3).all()
    simulation.assert_found(positions + refined.offsets, refined.rotations, 1.0, 1.0)


def test_multistart_finds_poses_without_any_orientation(simulation):
    torch.manual_seed(4)
    positions, _ = random_poses(simulation, 5, 90)
    poses = search_poses_multistart(
        simulation.extract(positions), simulation.reference, simulation.scale,
        uniform_grid_with_max_error(25).float(), (60, 35, RESOLUTION), keep=(12, 4),
    )  # fmt: skip
    simulation.assert_found(positions + poses.offsets, poses.rotations)


def test_rotation_from_vector_is_the_matrix_exponential():
    vectors = torch.randn(9, 3) * 90
    x, y, z = torch.deg2rad(vectors).unbind(-1)
    zero = torch.zeros_like(x)
    rows = [zero, x, -y, -x, zero, z, y, -z, zero]  # on zyx vectors
    expected = torch.linalg.matrix_exp(torch.stack(rows, -1).unflatten(-1, (3, 3)))
    assert torch.allclose(rotation_from_vector(vectors), expected, atol=1e-5)


def test_global_search_needs_no_starting_rotation(simulation):
    torch.manual_seed(3)
    positions, rotations = random_poses(simulation, 10, 90)
    assert angle_between(rotations, simulation.rotations).min() > 15
    candidates = uniform_grid_with_max_error(15.0).float()
    found = search_poses_global(
        simulation.extract(positions, 40.0), simulation.reference, rotations,
        simulation.scale, candidates, offset_grid(30, 10),
    )  # fmt: skip
    distance = (found.rotations[:, None] - candidates).abs().amax((-2, -1))
    assert distance.amin(1).max() < 1e-6
    simulation.assert_found(
        *simulation.refine(positions + found.offsets, found.rotations)
    )


def test_branch_and_bound_finds_poses_and_skips_orientations(simulation):
    torch.manual_seed(4)
    positions, rotations = random_poses(simulation, 5, 90)
    levels = levels_for(30.0, 160.0, n=2)
    found, scored = search_poses_branch_and_bound(
        simulation.extract(positions), simulation.reference, rotations,
        simulation.scale, levels, 15.0,
    )  # fmt: skip
    simulation.assert_found(positions + found.offsets, found.rotations, 5.0, 6.0)
    everything = len(uniform_grid_with_max_error(levels[-1].degrees))
    assert scored.shape == (len(positions), 2)
    assert scored[:, 1].float().mean() < 0.95 * everything


def test_relaxed_symmetry_finds_the_right_copy(simulation):
    n = len(simulation.positions)
    copies = point_group_operators("C4")[torch.arange(n) % 4]
    tilt = rotation_from_vector(torch.tensor([3.0, -4.0, 5.0]))
    local = local_rotations(8.0, 4.0)
    relaxed = relax_symmetry(local, "C4")
    assert relaxed.shape == (4 * len(local), 3, 3)

    def wrong(candidates):
        found = search_poses_local(
            simulation.extract(simulation.positions), simulation.reference,
            simulation.rotations @ copies @ tilt, simulation.scale, candidates,
            offset_grid(0, 1),
        )  # fmt: skip
        return angle_between(found.rotations, simulation.rotations) > 10

    assert torch.equal(wrong(local), torch.arange(n) % 4 != 0)
    assert not wrong(relaxed).any()


def test_offsets_follow_the_axes_of_the_particle(simulation):
    moved = simulation.rotations @ torch.tensor([30.0, 6.0, 0.0])
    found = search_poses_local(
        simulation.extract(simulation.positions + moved), simulation.reference,
        simulation.rotations, simulation.scale, torch.eye(3)[None],
        offset_grid((40, 0, 0), 5),
    )  # fmt: skip
    along = torch.einsum("nji,nj->ni", simulation.rotations, found.offsets)
    assert (along[:, 0] + 30).abs().max() < 5.01
    assert along[:, 1:].abs().max() < 1e-3


def test_offset_grid_has_a_range_for_each_axis():
    points = offset_grid((20, 10, 0), 5)
    assert points.abs().amax(0).tolist() == [20, 10, 0]
    assert ((points[:, 0] / 20) ** 2 + (points[:, 1] / 10) ** 2 <= 1 + 1e-3).all()
    assert len(offset_grid(5, 5)) == 7


def test_tilt_scales_are_the_scales_of_the_images(simulation):
    cross, power = tilt_scale_terms(
        simulation.extract(simulation.positions),
        simulation.reference,
        simulation.rotations,
    )
    fitted = cross.sum(0) / power.sum(0)
    assert torch.allclose(fitted, simulation.scale, atol=0.05, rtol=0.05)
