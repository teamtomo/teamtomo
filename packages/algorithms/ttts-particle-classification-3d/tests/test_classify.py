from dataclasses import replace

import pytest
import torch
from torch_cryo_image_models import ParticleImages
from torch_grid_utils import coordinate_grid
from torch_so3 import uniform_grid_with_max_error
from ttts_refine_particle_poses import (
    local_rotations,
    offset_grid,
    predict_images,
    prepare_reference,
    rotation_from_vector,
)

from ttts_particle_classification_3d import (
    ParticleBatch,
    PoseSearch,
    classify_particles,
    random_responsibilities,
)

BOX, N, N_TILTS = 24, 120, 9
CENTRES = [[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 5, 4], [-3, -4, 2.0]]


def density(centres):
    zyx = coordinate_grid((BOX,) * 3).float() - BOX // 2
    centres = torch.tensor(centres)
    return sum(torch.exp(-(zyx - c).square().sum(-1) / 5) for c in centres)


def simulate(volumes, states, noise=0.3):
    """Two series; the noise of one tilt is three times that of the others."""
    generator = torch.Generator().manual_seed(1)
    rotations = uniform_grid_with_max_error(25.0).float()
    rotations = rotations[torch.randperm(len(rotations), generator=generator)[:N]]
    a = torch.deg2rad(torch.linspace(-60, 60, N_TILTS))
    c, s, o = a.cos(), a.sin(), 0 * a
    projections = torch.stack([c, o, -s, o, o + 1, o, s, o, c], -1).view(-1, 3, 3)
    k = torch.fft.fftfreq(BOX)[:, None] ** 2 + torch.fft.rfftfreq(BOX) ** 2
    defocus = 20 + 40 * torch.rand(N, N_TILTS, 1, 1, generator=generator)
    transfer = -torch.sin(defocus * k + 0.1) * (k < 0.4**2)
    level = torch.full((N_TILTS, 1, 1), noise)
    level[4] *= 3
    batches = []
    for series, index in enumerate(torch.arange(N).split(N // 2)):
        images = ParticleImages(torch.empty(0), transfer[index], projections, 8.0)
        images = replace(images, dft=torch.empty(len(index), N_TILTS, BOX, 1))
        dft = torch.zeros(len(index), N_TILTS, BOX, BOX // 2 + 1, dtype=torch.complex64)
        for state, volume in enumerate(volumes):
            mine = states[index] == state
            some = replace(images, transfer=images.transfer[mine], dft=images.dft[mine])
            reference = prepare_reference(volume)
            dft[mine] = predict_images(some, reference, rotations[index][mine, None])[
                :, 0
            ]
        white = torch.randn(*dft.shape[:2], BOX, BOX, generator=generator)
        dft += level * torch.fft.rfftn(white, dim=(-2, -1)) / BOX * (k < 0.4**2)
        images = replace(images, dft=dft)
        scale = torch.ones(N_TILTS)
        batches.append(ParticleBatch(images, rotations[index], scale, index, series))
    return batches


def mask(centre, radius):
    zyx = coordinate_grid((BOX,) * 3).float() - BOX // 2 - torch.tensor(centre)
    return (radius + 1 - zyx.norm(dim=-1)).clamp(0, 1)


def accuracy(classes, truth):
    same = float((classes == truth).float().mean())
    return max(same, 1 - same)


@pytest.fixture(scope="module")
def particles():
    truth = (torch.arange(N) % 3 == 0).long()  # classes of different sizes
    return simulate(
        [density(CENTRES), density(CENTRES[:3] + CENTRES[4:])], truth
    ), truth


def best_of_starts(batches, **options):
    runs = []
    for seed in range(3):
        start = random_responsibilities(N, 2, torch.Generator().manual_seed(seed))
        solvent = mask([0.0, 0, 0], 10)
        runs.append(classify_particles(batches, start, solvent, **options))
    return max(runs, key=lambda r: r.history[-1]["log_likelihood"])


def test_separates_states_from_a_random_start(particles):
    batches, truth = particles
    result = best_of_starts(batches)
    assert accuracy(result.classes, truth) > 0.95
    assert sorted(result.class_weights.tolist()) == pytest.approx(
        [1 / 3, 2 / 3], abs=0.05
    )
    assert result.responsibilities.sum(1) == pytest.approx(torch.ones(N), abs=1e-5)


def test_measures_the_noise_of_every_tilt(particles):
    batches, _ = particles
    noise = best_of_starts(batches).noise[0][:, 3:9].mean(dim=1)
    expected = torch.full((N_TILTS,), 0.3**2)
    expected[4] *= 9
    assert noise == pytest.approx(expected, rel=0.15)


def test_focus_mask_decides_which_difference_separates_particles():
    # two independent differences: one large, one small
    big = [[-6, 5, 3.0], [-6, 6, 3.0]]
    small = [[6, -5, 0.0]]
    generator = torch.Generator().manual_seed(0)
    states = torch.randint(4, (N,), generator=generator)
    volumes = [density(CENTRES + big * (s % 2) + small * (s // 2)) for s in range(4)]
    batches = simulate(volumes, states)
    whole = best_of_starts(batches).classes
    focused = best_of_starts(batches, focus_mask=mask([6.0, -5, 0], 4)).classes
    assert accuracy(whole, states % 2) > 0.9
    assert accuracy(focused, states // 2) > 0.9
    assert accuracy(focused, states % 2) < 0.7


def test_scoring_with_the_particle_in_its_own_average_would_freeze_the_start():
    # noise strong enough that only averages without the particle can tell
    truth = torch.randint(2, (N,), generator=torch.Generator().manual_seed(5))
    volumes = [density(CENTRES), density(CENTRES[:3] + CENTRES[4:])]
    result = best_of_starts(simulate(volumes, truth, noise=1.0))
    assert accuracy(result.classes, truth) > 0.9


def test_pose_search_corrects_poses_and_classes(particles):
    batches, truth = particles
    generator = torch.Generator().manual_seed(3)
    moved, errors, shifts = [], [], []
    for batch in batches:
        error = rotation_from_vector(
            torch.randn(len(batch), 3, generator=generator) * 5
        )
        shift = torch.randn(len(batch), 3, generator=generator) * 5
        errors.append(error)
        shifts.append(shift)
        moved.append(batch.moved(batch.rotations @ error, shift))
    fixed = best_of_starts(moved)
    searches = [
        PoseSearch(local_rotations(2 * a, a), offset_grid(2 * d, d))
        for a, d in ((5, 5), (5, 5), (2.5, 2.5), (2.5, 2.5), (1.2, 1.2))
    ]
    result = classify_particles(
        moved, fixed.responsibilities, mask([0.0, 0, 0], 10), pose_searches=searches,
        iterations=6,
    )  # fmt: skip
    assert accuracy(result.classes, truth) > 0.95
    true = torch.cat([b.rotations for b in batches])
    own = result.poses.rotations[torch.arange(N), result.classes]
    offsets = result.poses.offsets[torch.arange(N), result.classes]

    def spread(rotations):  # each class may settle at any common rotation
        relative = rotations.mT @ true
        out = []
        for c in (0, 1):
            some = relative[result.classes == c]
            u, _, vt = torch.linalg.svd(some.mean(0))
            trace = ((u @ vt).mT @ some).diagonal(dim1=1, dim2=2).sum(-1)
            out.append(torch.rad2deg(((trace - 1) / 2).clamp(-1, 1).arccos()))
        return torch.cat(out).median()

    before = torch.cat([b.rotations for b in moved])
    assert spread(own) < 0.5 * spread(before)
    # and at any common displacement along the particle's axes
    left = torch.einsum("nji,nj->ni", true, torch.cat(shifts) + offsets)
    for c in (0, 1):
        left[result.classes == c] -= left[result.classes == c].mean(dim=0)
    before = torch.cat(shifts).norm(dim=-1).median()
    assert left.norm(dim=-1).median() < 0.3 * before
