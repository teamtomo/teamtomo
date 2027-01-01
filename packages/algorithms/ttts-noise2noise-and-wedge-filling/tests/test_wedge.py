import pytest
import torch
from torch_affine_utils.transforms_3d import Rx, Ry, Rz
from torch_noise2noise import (
    Noise2NoiseConfig,
    PatchPairs,
    UNet,
    train_network,
)
from torch_reconstruct_tomogram import reconstruct_subvolume

from ttts_noise2noise_and_wedge_filling import MissingWedgeConfig
from ttts_noise2noise_and_wedge_filling._loss import (
    _fourier_weighted_mse,
    _MissingWedgeLoss,
)
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _edge_beams,
    _measured_mask,
    _rotate_cube,
    _wedge_filling_rotations,
)

TILT_RANGES = [(-60, 60), (-69, 45)]
# how the tomogram is placed relative to the stage
STAGE_TO_TOMO = {
    "as on the stage": torch.eye(3),
    "flipped along z": torch.diag(torch.tensor([-1.0, 1.0, 1.0])),
    "levelled around x": Rx(20.0)[:3, :3],
    "levelled around y": Ry(10.0)[:3, :3],
    "tilt axis along x": Rz(90.0)[:3, :3],
}


@pytest.fixture(params=STAGE_TO_TOMO.values(), ids=STAGE_TO_TOMO.keys())
def stage2tomo(request):
    return request.param


@pytest.mark.parametrize("tilt_range", TILT_RANGES)
def test_measured_mask_holds_what_a_reconstruction_measures(
    make_tilt_series, tilt_range, stage2tomo
):
    """A reconstruction from images of noise has power there, and hardly elsewhere."""
    n = 32
    tilt_series = make_tilt_series(*tilt_range, stage2tomo=stage2tomo, pixel_spacing=1)
    images = torch.randn(
        (len(tilt_series.tilt_angles), 2 * n, 2 * n),
        generator=torch.Generator().manual_seed(0),
    )
    volume = reconstruct_subvolume(
        tilt_series,
        torch.zeros(3),
        sidelength=n,
        images=images,
        preprocess=False,
        edge_taper=0,
        weight_floor=1,
    )
    power = torch.fft.rfftn(volume).abs() ** 2
    measured = _measured_mask((n, n, n), _edge_beams(tilt_series))
    assert 0.5 < measured.float().mean() < 0.8
    assert power[~measured].mean() < 0.1 * power[measured].mean()


@pytest.mark.parametrize("tilt_angle", [-60.0, -45.0, 0.0, 50.0])
def test_measured_mask_includes_the_slices_of_the_outermost_tilts(
    make_tilt_series, tilt_angle
):
    """Including the tilt axis, which every tilt measures."""
    beams = _edge_beams(make_tilt_series(tilt_angle, tilt_angle + 30))
    mask = _measured_mask((16, 16, 16), beams)
    assert mask[0, :, 0].all()
    if tilt_angle == 0:
        assert mask[0].all()
    if tilt_angle == -45:  # kz = -kx
        assert all(mask[-k, 0, k] for k in range(1, 8))
        assert not any(mask[k, 0, k] for k in range(1, 8))


@pytest.mark.parametrize("n", [15, 16])
@pytest.mark.parametrize("tilt_range", TILT_RANGES)
def test_masking_is_a_projection(make_tilt_series, n, tilt_range, stage2tomo):
    """Masking twice changes nothing, also at the Nyquist frequency."""
    volume = torch.rand((n, n, n), dtype=torch.float64)
    beams = _edge_beams(make_tilt_series(*tilt_range, stage2tomo=stage2tomo))
    mask = _measured_mask((n, n, n), beams)
    masked = _apply_fourier_filter(volume, mask)
    assert not torch.allclose(masked, volume)
    assert torch.allclose(_apply_fourier_filter(masked, mask), masked, atol=1e-12)


@pytest.mark.parametrize("n", [15, 16])
@pytest.mark.parametrize("tilt_range", TILT_RANGES)
def test_mask_of_rotated_beams_matches_rotated_volume(
    make_tilt_series, n, tilt_range, stage2tomo
):
    volume = torch.rand((2, n, n, n), dtype=torch.float64)
    beams = _edge_beams(make_tilt_series(*tilt_range, stage2tomo=stage2tomo))
    masked = _apply_fourier_filter(volume, _measured_mask((n, n, n), beams))
    rotations = _wedge_filling_rotations()
    rotated_masks = _measured_mask((n, n, n), beams @ rotations.mT)
    for rotation, rotated_mask in zip(rotations, rotated_masks, strict=True):
        expected = _apply_fourier_filter(_rotate_cube(volume, rotation), rotated_mask)
        assert torch.allclose(_rotate_cube(masked, rotation), expected, atol=1e-12)


def test_wedge_turns_with_the_patches_from_train_network(make_tilt_series, stage2tomo):
    """However patches are augmented, their wedge is where the loss expects it."""
    shape = (16, 16, 16)
    beams = _edge_beams(make_tilt_series(-69, 45, stage2tomo=stage2tomo))
    volume = torch.rand(shape, generator=torch.Generator().manual_seed(0))
    volume = _apply_fourier_filter(volume, _measured_mask(shape, beams))
    seen = []

    def loss_function(predict, pairs, generator):
        seen.append(pairs)
        return predict(pairs.inputs).mean()

    config = Noise2NoiseConfig(
        patch_sidelength=16,
        batch_size=16,
        n_steps=2,
        depth=1,
        base_channels=2,
        validation_fraction=0,
    )
    train_network(volume, volume, 3, loss_function, config)
    patches = torch.cat([pairs.inputs for pairs in seen])[:, 0]
    orientations = torch.cat([pairs.orientations for pairs in seen])
    assert len(torch.unique(patches, dim=0)) > 1
    masks = _measured_mask(shape, beams @ orientations.mT)
    assert torch.allclose(_apply_fourier_filter(patches, masks), patches, atol=1e-5)


def test_rotate_cube_is_an_active_rotation():
    """A voxel at `r` from the centre ends up at `R @ r`."""
    offset = torch.tensor([1.0, 2.0, 3.0])
    volume = torch.zeros((9, 9, 9))
    volume[tuple((offset + 4).int())] = 1
    for rotation in _wedge_filling_rotations():
        rotated = _rotate_cube(volume, rotation)
        assert rotated[tuple((rotation @ offset + 4).int())] == 1


def test_wedge_filling_rotations_measure_part_of_the_wedge(
    make_tilt_series, stage2tomo
):
    rotations = _wedge_filling_rotations()
    assert len(torch.unique(rotations, dim=0)) == 20
    assert torch.allclose(torch.linalg.det(rotations), torch.ones(20))
    beams = _edge_beams(make_tilt_series(stage2tomo=stage2tomo))
    wedge = ~_measured_mask((16, 16, 16), beams)
    rotated_masks = _measured_mask((16, 16, 16), beams @ rotations.mT)
    assert (rotated_masks & wedge).flatten(1).any(dim=1).all()


@pytest.mark.parametrize("n", [7, 8])
def test_fourier_weighted_mse_with_equal_weights_is_mse(n):
    predictions, targets = torch.rand((2, 3, 1, n, n, n), dtype=torch.float64)
    weights = torch.full((3, 1, n, n, n // 2 + 1), 5.0)
    loss = _fourier_weighted_mse(predictions, targets, weights)
    assert float(loss) == pytest.approx(float(((predictions - targets) ** 2).mean()))


def test_missing_wedge_loss_ignores_the_wedge_of_the_target(
    make_tilt_series, stage2tomo
):
    """What the other half holds in its missing wedge can't affect training."""
    config = MissingWedgeConfig(patch_sidelength=8, depth=2, base_channels=4)
    tilt_series = [
        make_tilt_series(*tilt_range, stage2tomo=stage2tomo)
        for tilt_range in TILT_RANGES
    ]
    loss_function = _MissingWedgeLoss(
        tilt_series,
        pixel_spacing=6.5,
        phase_flipped=False,
        config=config,
        device=torch.device("cpu"),
    )
    network = UNet(ndim=3, depth=2, base_channels=4)
    inputs, targets, wedge_content = torch.rand((3, 4, 1, 8, 8, 8))
    image_indices = torch.tensor([0, 1, 1, 0])
    flip_y, flip_zx = (
        torch.diag(torch.tensor(signs)) for signs in ([1.0, -1, 1], [-1.0, 1, -1])
    )
    orientations = torch.stack([torch.eye(3), torch.eye(3), flip_y, flip_zx])
    beams = torch.stack([_edge_beams(tilt_series[i]) for i in image_indices])
    measured = _measured_mask((8, 8, 8), beams @ orientations.mT)[:, None]
    # the noise added to the inputs is made from the targets, so leave it out
    loss_function._wedge_noise = lambda pairs: torch.zeros_like(pairs.inputs)

    def loss(targets):
        pairs = PatchPairs(inputs, targets, image_indices, orientations)
        generator = torch.Generator().manual_seed(0)
        return float(loss_function(network, pairs, generator).detach())

    in_wedge = _apply_fourier_filter(wedge_content, ~measured)
    assert loss(targets + in_wedge) == pytest.approx(loss(targets), rel=1e-5)
    outside_wedge = _apply_fourier_filter(wedge_content, measured)
    assert loss(targets + outside_wedge) != pytest.approx(loss(targets), rel=1e-3)
