import math

import pytest
import torch
from torch_cryo_image_models import (
    Exposure,
    TiltSeries,
    extract_particle_images,
    whiten_tilt_images,
)
from torch_ctf import CTF
from torch_fourier_rescale import fourier_rescale_rfft_3d
from torch_fourier_slice import (
    extract_central_slices_rfft_3d,
    prepare_volume_for_slicing,
    project_3d_to_2d,
)
from torch_grid_utils import coordinate_grid
from torch_so3 import uniform_grid_with_max_error

from ttts_template_matching import (
    OrientationLimit,
    find_peaks,
    match_template,
    matching,
)
from ttts_template_matching.matching import NEGLIGIBLE, _search, _search_limited
from ttts_template_matching.tiling import tile_mask

# fine detail and a low voltage, so that the CTF changes within this small volume
BOX, PIXEL, RESOLUTION, SIZE = 16, 1.0, 2.7, 192
SHAPE = (108, 72, 72)
# zyx voxels from the centre
VOXELS = torch.tensor([[-48, -20, -20], [-25, 18, -16], [26, -16, 20], [47, 19, 17]])

if torch.backends.mps.is_available():
    DEVICES = ["cpu", "mps"]
else:
    DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


class Simulation:
    """Particles at known poses in tilt images, each with the CTF of its own height."""

    def __init__(self, n_tilts=11, size=(SIZE, SIZE), shape=SHAPE):
        self.shape = shape
        torch.manual_seed(0)
        doses = torch.linspace(0, 1, n_tilts).tolist()
        self.tilt_series = TiltSeries(
            torch.linspace(-50, 50, n_tilts), 5.0,
            torch.randn(n_tilts, 2) * 1.5 * PIXEL,
            ctf=CTF(torch.full((n_tilts,), 0.05), 20.0, 0.0, 0.07, 0.0),
            exposures=[
                Exposure(pixel_spacing=PIXEL, n_frames=1, dose_per_frame=0.1,
                         pre_exposure=dose)
                for dose in doses
            ],
        )  # fmt: skip
        self.rotations = uniform_grid_with_max_error(35).float()
        self.chosen = torch.tensor([3, 20, 41, 66]) % len(self.rotations)
        self.template = blobs(BOX)
        self.positions = VOXELS * PIXEL
        patch = 64
        images = torch.zeros(n_tilts, *size)
        empty = self.cut(images, self.positions, patch, 2 * PIXEL)
        big = torch.nn.functional.pad(self.template, [(patch - BOX) // 2] * 6)
        yx = self.tilt_series.project_points(self.positions) / PIXEL
        yx = yx + torch.tensor(size) // 2
        padded = torch.nn.functional.pad(images, [patch] * 4)
        for i, r in enumerate(self.rotations[self.chosen]):
            projections = project_3d_to_2d(
                big, empty.projections @ r, shifts_2d=yx[i] - yx[i].round()
            )
            dft = torch.fft.rfftn(projections, dim=(-2, -1)) * empty.transfer[i]
            patches = torch.fft.irfftn(dft, s=(patch, patch), dim=(-2, -1))
            for t, (y, x) in enumerate((yx[i].round().long() + patch // 2).tolist()):
                padded[t, y : y + patch, x : x + patch] += patches[t]
        self.images = padded[:, patch:-patch, patch:-patch]

    def cut(self, images, positions, box=BOX, resolution=RESOLUTION):
        return extract_particle_images(
            images, self.tilt_series, positions, box, resolution, PIXEL,
            low_resolution=1e9,
        )  # fmt: skip

    def match(self, images, device="cpu", rotations=None, **options):
        rotations = self.rotations if rotations is None else rotations
        self.tilt_series.to(device)
        try:
            return match_template(
                images.to(device), self.tilt_series, self.template, rotations,
                self.shape, PIXEL, RESOLUTION, 1e9, **options,
            )  # fmt: skip
        finally:
            self.tilt_series.to("cpu")


def blobs(d):
    """An asymmetric, chiral density."""
    zyx = coordinate_grid((d,) * 3).float() - d // 2
    centres = torch.tensor([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 4, 3], [-3, -3, 2.0]])
    return sum(torch.exp(-(zyx - c).square().sum(-1) / 3) for c in centres)


@pytest.fixture(scope="module")
def simulation():
    return Simulation()


@pytest.fixture(scope="module")
def matches(simulation):
    return simulation.match(simulation.images)


@pytest.fixture(scope="module")
def odd_simulation():
    return Simulation(size=(191, 193), shape=(109, 71, 73))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sizes", ["simulation", "odd_simulation"])
def test_finds_particles_at_every_height(request, sizes, device):
    simulation = request.getfixturevalue(sizes)
    found = simulation.match(simulation.images, device)
    positions, rotations, _ = found.find_particles(min_distance=15 * PIXEL, n=4)
    distance = torch.cdist(simulation.positions, positions.cpu())
    nearest = distance.argmin(dim=1)
    assert distance.amin(dim=1).max() <= PIXEL
    expected = simulation.rotations[simulation.chosen]
    assert torch.allclose(rotations.cpu()[nearest], expected)


def test_scores_are_those_of_the_2d_images(simulation, matches):
    """Against cutting out each particle and comparing it with its own CTF."""
    box = 64  # the CTF spreads the signal well beyond the template
    images = simulation.cut(simulation.images, simulation.positions, box)
    template = torch.nn.functional.pad(simulation.template, [(box - BOX) // 2] * 6)
    poses = images.projections @ simulation.rotations[simulation.chosen][:, None]
    b = images.box
    slices = extract_central_slices_rfft_3d(
        fourier_rescale_rfft_3d(
            prepare_volume_for_slicing(template) / box,
            (2 * box,) * 3,
            (2 * b,) * 3,
            fftshift=False,
        ),
        poses.reshape(-1, 3, 3).mT,
        output_shape=(b, b),
    )
    model = slices.unflatten(0, poses.shape[:2]) * images.transfer
    weights = torch.full((b // 2 + 1,), 2.0)
    weights[0] = 1
    cross = ((images.dft * model.conj()).real * weights).sum(dim=(-3, -2, -1))
    norm = (model.abs().square() * weights).sum(dim=(-3, -2, -1)).sqrt()
    centre = torch.tensor(SHAPE) // 2
    scores = matches.scores[tuple((VOXELS + centre).T)]
    assert torch.allclose(scores, cross / norm, rtol=0.03)


def test_angular_error_scores_particles_between_rotations_higher(simulation):
    turn = torch.linalg.matrix_exp(
        torch.deg2rad(torch.tensor(25.0))
        * torch.tensor([[0.0, -0.6, 0.0], [0.6, 0.0, -0.8], [0.0, 0.8, 0.0]])
    )
    near = simulation.rotations[simulation.chosen] @ turn
    at = tuple((VOXELS + torch.tensor(SHAPE) // 2).T)
    sharp, averaged = (
        simulation.match(simulation.images, rotations=near, angular_error=e).scores[at]
        for e in (0.0, 25.0)
    )
    assert (averaged > 1.005 * sharp).all()


def test_noise_has_unit_variance(simulation):
    torch.manual_seed(1)
    noise = torch.randn_like(simulation.images)
    simulation.tilt_series.to("cpu")
    found = match_template(
        noise, simulation.tilt_series, simulation.template, simulation.rotations[:1],
        SHAPE, PIXEL, RESOLUTION, 1e9,
    )  # fmt: skip
    values = found.scores[found.scores.isfinite()]
    assert values.std() == pytest.approx(1, abs=0.05)
    assert values.mean() == pytest.approx(0, abs=0.1)


def test_noise_has_unit_variance_at_the_edges_of_images(simulation):
    """The images are faded there, over 24 pixels."""
    torch.manual_seed(1)
    square = searched = 0
    for rotation in simulation.rotations[:6]:
        found = match_template(
            torch.randn_like(simulation.images), simulation.tilt_series,
            simulation.template, rotation[None], (8, SIZE, SIZE), PIXEL, RESOLUTION,
            1e9,
        )  # fmt: skip
        seen = found.scores.isfinite()
        square = square + torch.where(seen, found.scores, 0).square()
        searched = searched + seen
    for dims in ((0, 2), (0, 1)):  # distance to the edges in y, and in x
        deviation = (square.sum(dims) / searched.sum(dims)).sqrt()
        strips = torch.stack([deviation, deviation.flip(0)])[:, :24].unflatten(
            1, (3, 8)
        )
        assert torch.allclose(strips.mean(dim=(0, 2)), torch.ones(3), atol=0.12)


def test_a_blank_tilt_gets_no_weight(simulation):
    images = simulation.images.clone()
    images[3] = 0
    images[7] = 5
    torch.manual_seed(1)
    seen = torch.ones(len(images), dtype=torch.bool)
    seen[[3, 7]] = False
    images[seen] += 0.05 * torch.randn_like(images[seen])
    whitened, filters = whiten_tilt_images(images)
    found = simulation.match(whitened, whitening=filters)
    only_seen = simulation.match(
        whitened, whitening=torch.where(seen[:, None], filters, 0)
    )
    assert not filters[~seen].any()
    assert torch.allclose(found.scores, only_seen.scores)
    positions, _, _ = found.find_particles(min_distance=15 * PIXEL, n=4)
    nearest = torch.cdist(simulation.positions, positions).amin(dim=1)
    assert nearest.max() <= PIXEL


def test_a_tilt_series_without_ctf_is_an_error(simulation):
    bare = TiltSeries(simulation.tilt_series.tilt_angles, 5.0, torch.zeros(11, 2))
    with pytest.raises(ValueError, match="ctf is not set"):
        match_template(
            simulation.images, bare, simulation.template, simulation.rotations, SHAPE,
            PIXEL, RESOLUTION,
        )  # fmt: skip


def test_an_empty_range_of_detail_is_an_error(simulation):
    with pytest.raises(ValueError, match="no detail between them"):
        match_template(
            simulation.images, simulation.tilt_series, simulation.template,
            simulation.rotations, SHAPE, PIXEL, 30.0, 20.0,
        )  # fmt: skip


def test_uneven_images_leave_no_artifacts_at_their_edges(simulation):
    torch.manual_seed(1)
    noise = torch.randn_like(simulation.images)
    ramp = torch.linspace(-3, 3, SIZE)
    simulation.tilt_series.to("cpu")
    found = match_template(
        noise + ramp, simulation.tilt_series, simulation.template,
        simulation.rotations[:1], (16, SIZE, SIZE), PIXEL, RESOLUTION, 1e9,
    )  # fmt: skip
    edge = torch.ones(SIZE, dtype=torch.bool)
    edge[32:-32] = False
    strongest = found.scores.nan_to_num(neginf=0).abs().amax(dim=(0, 1))
    assert strongest[edge].max() < 1.5 * strongest[~edge].max()


@pytest.mark.parametrize("coarser", [1, 2])
def test_mask_changes_only_where_it_searches(simulation, matches, coarser):
    mask = torch.zeros([n // coarser for n in SHAPE], dtype=torch.bool)
    mask[: 30 // coarser, 8 // coarser : 24 // coarser, : 40 // coarser] = True
    mask[60 // coarser : 70 // coarser, 50 // coarser :, 48 // coarser :] = True
    found = simulation.match(simulation.images, sample_mask=mask)
    inside = found.scores.isfinite()
    fine = mask
    for dim in range(3):
        fine = fine.repeat_interleave(coarser, dim)
    assert (inside | ~matches.scores.isfinite())[fine].all()
    assert inside.sum() < 1.6 * fine.sum()
    assert torch.allclose(found.scores[inside], matches.scores[inside], atol=2e-3)
    same = found.rotation_indices[inside] == matches.rotation_indices[inside]
    assert same.float().mean() > 0.999


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("either_way, at_once", [(True, 10_000), (False, 50)])
def test_orientation_limit_keeps_the_best_accepted_rotation(
    device, either_way, at_once, monkeypatch
):
    """Against searching each rotation everywhere and choosing voxel by voxel."""
    monkeypatch.setattr(matching, "MAX_TURNED", at_once * BOX**3)
    torch.manual_seed(2)
    shape = (40, 70, 70)
    volume = torch.randn([n + BOX for n in shape], device=device)
    rotations = uniform_grid_with_max_error(35).float().to(device)
    assert 50 < len(rotations) < 10_000
    norms = 1 + torch.rand(len(rotations), device=device)
    template = blobs(BOX).to(device)
    zyx = coordinate_grid(shape, device=device).long()
    voxels = zyx[(zyx[..., 0] - 5 - zyx[..., 1] // 3).abs() < 3]
    directions = torch.tensor([0.5, 0.2, 0.9], device=device) - voxels / 400
    limit = OrientationLimit(
        voxels, torch.nn.functional.normalize(directions, dim=-1),
        torch.tensor([0.6, 0.0, 0.8], device=device), 30, either_way,
    )  # fmt: skip
    searched = limit.mask(shape)

    def empty():
        scores = torch.full(shape, -torch.inf, device=device)
        return scores, torch.zeros(shape, dtype=torch.int32, device=device)

    scores, indices = empty()
    _search_limited(
        volume, template, rotations, norms, searched, limit, scores, indices
    )

    accepted = limit.accepts(limit.directions, limit.template_axis @ rotations.mT)
    at = tuple(voxels.T)
    expected = torch.full(accepted.shape, -torch.inf, device=device)
    for k in range(len(rotations)):
        one, _ = empty()
        _search(
            volume,
            template,
            rotations[k : k + 1],
            norms[k : k + 1],
            searched,
            2**22,
            one,
            _,
        )
        expected[:, k] = torch.where(accepted[:, k], one[at], -torch.inf)
    best, which = expected.max(dim=1)
    assert 0 < accepted.any(dim=0).sum() < len(rotations)
    seen = best.isfinite()
    noise = (template.square().sum().sqrt() / norms.min()).item()
    assert torch.allclose(scores[at][seen], best[seen], rtol=0, atol=0.15 * noise)
    assert (scores[at][seen] - best[seen]).std() < math.sqrt(NEGLIGIBLE) * noise
    assert (indices[at][seen] == which[seen]).float().mean() > 0.95
    assert scores.isfinite().sum() == seen.sum()


def test_orientation_limit_finds_particles(simulation):
    """The true direction of each particle's axis is enough to find all of them."""
    axis = torch.tensor([1.0, 0.0, 0.0])
    zyx = coordinate_grid(SHAPE).long()
    centres = VOXELS + torch.tensor(SHAPE) // 2
    near = (zyx[..., None, :] - centres).abs().amax(dim=-1) < 4
    voxels = near.any(dim=-1).nonzero()
    directions = (simulation.rotations[simulation.chosen] @ axis)[
        near[tuple(voxels.T)].float().argmax(dim=-1)
    ]
    limit = OrientationLimit(voxels, directions, axis, 20, either_way=False)
    found = simulation.match(simulation.images, orientation_limit=limit)
    positions, rotations, _ = found.find_particles(min_distance=15 * PIXEL, n=4)
    nearest = torch.cdist(simulation.positions, positions).min(dim=1)
    assert nearest.values.max() <= PIXEL
    expected = simulation.rotations[simulation.chosen]
    assert torch.allclose(rotations[nearest.indices], expected)


@pytest.mark.parametrize("ratio", [(1, 3), (1, 4), (1, 8), (2, 3), (4, 3), (2, 1)])
def test_resampled_mask_keeps_all_that_it_overlaps(ratio):
    """One voxel at a time, against the extents of the voxels."""
    new, old = 12 * ratio[0], 12 * ratio[1]
    i, j = torch.arange(new)[:, None], torch.arange(old)
    overlaps = (i * old < (j + 1) * new) & (j * new < (i + 1) * old)
    for k in range(old):
        mask = torch.zeros(old, 2, 2)
        mask[k] = 1
        found = matching._resample_mask(mask, (new, 2, 2))
        assert (found == overlaps[:, k, None, None]).all()


def test_an_empty_mask_is_not_searched(simulation):
    found = simulation.match(simulation.images, sample_mask=torch.zeros(SHAPE))
    assert found.scores.isinf().all()
    assert len(found.find_particles(100, 5)[0]) == 0


def test_tiles_cover_the_mask_and_follow_it():
    zyx = coordinate_grid((60, 300, 300)).float()
    sheet = (zyx[..., 0] - zyx[..., 1] / 6).abs() < 5
    tiling = tile_mask(sheet, 16)
    covered = torch.zeros_like(sheet)
    for corner in tiling.corners:
        box = zip(corner, tiling.size, strict=True)
        covered[tuple(slice(c, c + s) for c, s in box)] = True
    assert covered[sheet].all()
    voxels = len(tiling.corners) * torch.tensor(tiling.fft_size).prod()
    assert voxels < 0.8 * 76 * 316 * 316


def test_peaks_are_apart_and_best_first():
    torch.manual_seed(0)
    scores = torch.randn(30, 40, 50)
    index = find_peaks(scores, 6, 50)
    values = scores[tuple(index.T)]
    assert (values.diff() <= 0).all()
    assert values[0] == scores.max()
    distance = torch.cdist(index.float(), index.float()) + torch.eye(len(index)) * 99
    assert distance.min() >= 6
