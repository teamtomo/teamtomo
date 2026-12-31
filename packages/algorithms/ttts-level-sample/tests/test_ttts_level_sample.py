import pytest
import torch
from torch_affine_utils.transforms_3d import Rx, Ry
from torch_cryo_image_models import TiltSeries

from ttts_level_sample import (
    SampleSlab,
    _level,
    fit_sample_slab,
    level_sample,
    levelling_transform,
    refine_sample_slab,
    segment_sample,
)

SPACING = 20.0
GEOMETRY = [
    "tilt_angles",
    "tilt_axis_angle",
    "sample_translations",
    "x_tilts",
    "scales",
]


def slab_normal(x_tilt: float, y_tilt: float) -> torch.Tensor:
    return (Ry(y_tilt) @ Rx(x_tilt)).reshape(4, 4)[:3, 0]


def voxel_positions(shape, spacing=SPACING) -> torch.Tensor:
    axes = [(torch.arange(n) - n // 2) * spacing for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).float()


def slab_mask(normal, offset, thickness, shape=(160, 120, 140)) -> torch.Tensor:
    height = voxel_positions(shape) @ normal
    return (height - offset).abs() <= thickness / 2


def damage(mask: torch.Tensor) -> torch.Tensor:
    """Holes, ice on the surface, a missing corner and scattered false positives."""
    mask = mask.clone()
    mask[:, 20:40, 30:60] = False
    mask[60:95, 70:90, 90:110] = False
    mask[:, 90:, :30] = False
    top = mask.shape[0] - 1 - mask.flip(0).int().argmax(dim=0)
    for y, x in ((60, 20), (100, 80)):
        mask[top[y, x] : top[y, x] + 25, y : y + 15, x : x + 20] = True
    generator = torch.Generator().manual_seed(0)
    return mask | (torch.rand(mask.shape, generator=generator) < 1e-4)


@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize(
    "x_tilt, y_tilt, offset, thickness",
    [(0, 0, 0, 1500), (3, -10, 200, 1500), (-15, 12, -150, 1000)],
)
def test_fit_sample_slab(x_tilt, y_tilt, offset, thickness, damaged):
    normal = slab_normal(x_tilt, y_tilt)
    mask = slab_mask(normal, offset, thickness)
    slab = fit_sample_slab(damage(mask) if damaged else mask, SPACING)
    angle = torch.rad2deg(torch.linalg.norm(slab.normal_zyx - normal))
    assert angle < 0.3
    assert slab.offset == pytest.approx(offset, abs=SPACING / 2)
    assert slab.thickness == pytest.approx(thickness, abs=1.5 * SPACING)


def test_fit_sample_slab_running_out_of_the_volume():
    """Most of the top surface is above the volume."""
    normal = slab_normal(0, 20)
    mask = slab_mask(normal, 300, 1500, shape=(80, 120, 140))
    assert mask[-1].float().mean() > 0.5
    slab = fit_sample_slab(mask, SPACING)
    assert torch.allclose(slab.normal_zyx, normal, atol=5e-3)
    assert slab.offset == pytest.approx(300, abs=SPACING / 2)


@pytest.mark.parametrize("fill", [False, True])
def test_fit_sample_slab_without_surfaces(fill):
    with pytest.raises(ValueError, match="columns of the sample mask"):
        fit_sample_slab(torch.full((20, 30, 30), fill), SPACING)


@pytest.mark.parametrize("x_tilt, y_tilt", [(3, -9), (-1, 1)])
def test_refine_sample_slab(x_tilt, y_tilt):
    """Texture in a tilted slab, and more noise on one side of every slice."""
    normal, shape = slab_normal(x_tilt, y_tilt), (120, 160, 160)
    generator = torch.Generator().manual_seed(0)
    texture, noise = torch.randn(2, *shape, generator=generator)
    noise *= torch.linspace(0.7, 1.4, shape[2])
    tomogram = noise + 1.5 * texture * slab_mask(normal, 150, 1200, shape)
    flat = SampleSlab(torch.tensor([1.0, 0, 0]), 0.0, 800.0)
    slab = refine_sample_slab(tomogram, SPACING, flat)
    angle = torch.rad2deg(torch.linalg.norm(slab.normal_zyx - normal))
    assert angle < 0.5
    assert slab.offset == pytest.approx(150, abs=SPACING)
    assert slab.thickness == pytest.approx(1200, abs=3 * SPACING)


@pytest.fixture(scope="module")
def sample_below_contrast() -> torch.Tensor:
    """A sample from z = 200 to 1800 Å, and stronger contrast in the lowest 400 Å."""
    tomogram = torch.randn(250, 128, 128, generator=torch.Generator().manual_seed(0))
    tomogram[135:215] *= 1.5
    tomogram[:20] *= 2.0
    return tomogram


def test_refine_sample_slab_ignores_contrast_far_from_the_start(
    sample_below_contrast, recwarn
):
    start = SampleSlab(torch.tensor([1.0, 0, 0]), 1000.0, 1600.0)
    slab = refine_sample_slab(sample_below_contrast, SPACING, start)
    assert slab.offset == pytest.approx(1000, abs=2 * SPACING)
    assert slab.thickness == pytest.approx(1600, abs=3 * SPACING)
    assert not recwarn


def test_refine_sample_slab_warns_without_surfaces_near_the_start(
    sample_below_contrast,
):
    start = SampleSlab(torch.tensor([1.0, 0, 0]), -800.0, 600.0)
    with pytest.warns(UserWarning, match="no slab was found"):
        refine_sample_slab(sample_below_contrast, SPACING, start)


def test_levelling_transform():
    normal = slab_normal(-15, 12)
    levelling = levelling_transform(SampleSlab(normal, 250.0, 1000.0))
    rotation, shift = levelling[:3, :3], levelling[:3, 3]
    assert torch.allclose(rotation @ rotation.mT, torch.eye(3), atol=1e-6)
    assert torch.linalg.det(rotation) == pytest.approx(1)
    assert torch.allclose(rotation @ normal, torch.tensor([1.0, 0, 0]), atol=1e-6)
    assert shift.tolist() == [-250.0, 0.0, 0.0]


@pytest.mark.parametrize("pixel_spacing, n_slices", [(20.0, 80), (10.0, 40), (5.0, 40)])
def test_segment_sample(pixel_spacing, n_slices, monkeypatch):
    """The network sees slices at most 10 Å apart; the sample is what is not void."""
    seen = []

    def bright_is_void(tomogram, spacing, feature, *, z_spacing, device):
        seen.append((tomogram.shape, spacing, feature, z_spacing))
        return tomogram

    monkeypatch.setattr(_level, "predict_probabilities", bright_is_void)
    tomogram = torch.ones(40, 6, 5)
    tomogram[10:25] = 0
    mask = segment_sample(tomogram, pixel_spacing, device="cpu")
    assert seen == [((n_slices, 6, 5), pixel_spacing, "void", None)]
    assert torch.equal(mask, tomogram == 0)


@pytest.fixture
def tilt_series() -> TiltSeries:
    """A series that already has a rotated, reflected and shifted tomogram frame."""
    stage2tomo = (Ry(4.0) @ Rx(-2.0)).reshape(4, 4) @ torch.diag(
        torch.tensor([-1.0, 1, 1, 1])
    )
    stage2tomo[:3, 3] = torch.tensor([30.0, -20.0, 10.0])
    n_tilts = 41
    return TiltSeries(
        tilt_angles=torch.linspace(-60, 60, n_tilts),
        tilt_axis_angle=torch.full((n_tilts,), 5.0),
        sample_translations=torch.linspace(-40, 40, 2 * n_tilts).reshape(-1, 2),
        x_tilts=0.5,
        scales=torch.linspace(0.99, 1.01, n_tilts),
        stage2tomo=stage2tomo,
        pixel_spacing=SPACING,
    )


def project_specks(tilt_series: TiltSeries, specks: torch.Tensor) -> torch.Tensor:
    """`(n_tilts, 100, 100)` images of dense points in tomogram space."""
    n = 100
    pixels = (tilt_series.project_points(specks) / SPACING + n // 2).round().long()
    images = torch.zeros(len(tilt_series.tilt_angles), n, n)
    for image, (y, x) in zip(images, pixels.permute(1, 2, 0), strict=True):
        inside = (y >= 0) & (y < n) & (x >= 0) & (x < n)
        image.index_put_(
            (y[inside], x[inside]), torch.ones(int(inside.sum())), accumulate=True
        )
    return images


def segment_specks(tomogram, pixel_spacing, *, device=None):
    """Stand-in for the network: the neighbourhood of bright voxels."""
    window = 5
    bright = (tomogram > 6 * tomogram.std()).float()[None, None]
    counts = torch.nn.functional.avg_pool3d(bright, window, 1, window // 2)[0, 0]
    return counts > 0


def test_level_sample_sets_only_stage2tomo(tilt_series, monkeypatch):
    normal, offset = slab_normal(6, -9), 160.0
    mask = slab_mask(normal, offset, 700)
    monkeypatch.setattr(_level, "_reconstruct", lambda *args: None)
    monkeypatch.setattr(_level, "segment_sample", lambda *args, **kwargs: mask)
    monkeypatch.setattr(_level, "refine_sample_slab", lambda t, p, slab: slab)
    before = tilt_series.copy()
    images = torch.zeros(41, 8, 8)
    result = level_sample(tilt_series, images, device="cpu")

    for name in [*GEOMETRY, "stage2tomo"]:
        assert torch.equal(getattr(tilt_series, name), getattr(before, name)), name
    for name in GEOMETRY:
        new, old = getattr(result.tilt_series, name), getattr(before, name)
        assert torch.equal(new, old), name
    assert torch.equal(result.tilt_series.stage2tomo, result.stage2tomo)
    assert torch.allclose(result.stage2tomo, result.levelling @ before.stage2tomo)
    assert torch.linalg.det(result.stage2tomo[:3, :3]) == pytest.approx(-1)

    # points on the mid-plane go to z = 0, and project to the same detector positions
    points = 1000 * torch.randn(50, 3, generator=torch.Generator().manual_seed(0))
    points += (offset - points @ normal)[:, None] * normal
    levelled = points @ result.levelling[:3, :3].mT + result.levelling[:3, 3]
    assert levelled[:, 0].abs().max() < 15
    assert torch.allclose(
        result.tilt_series.project_points(levelled),
        before.project_points(points),
        atol=1e-2,
    )


def test_level_sample_round_trip(tilt_series, monkeypatch):
    """A slab of specks, simulated tilted and off-centre, comes out level."""
    monkeypatch.setattr(_level, "segment_sample", segment_specks)
    generator = torch.Generator().manual_seed(0)
    specks = (torch.rand(400, 3, generator=generator) - 0.5) * torch.tensor(
        [500.0, 2600, 2600]
    )
    tilted = SampleSlab(slab_normal(5, -8), 120.0, 500.0)
    to_level = levelling_transform(tilted)
    specks = (specks - to_level[:3, 3]) @ to_level[:3, :3]
    images = project_specks(tilt_series, specks)

    options = {"depth": 1600, "device": "cpu"}
    first = level_sample(tilt_series, images, **options)
    assert first.slab.tilt == pytest.approx(tilted.tilt, abs=1)
    assert torch.allclose(first.slab.normal_zyx, tilted.normal_zyx, atol=0.02)
    assert first.slab.offset == pytest.approx(tilted.offset, abs=SPACING)

    second = level_sample(first.tilt_series, images, **options)
    assert second.slab.tilt < 1
    assert abs(second.slab.offset) < SPACING
