import pytest
import torch
from torch_affine_utils.transforms_3d import Ry
from torch_noise2noise_denoising import (
    Noise2NoiseConfig,
    PatchPairs,
    UNet,
    train_network,
)

from ttts_noise2noise_and_wedge_filling import MissingWedgeConfig, TomogramCTF
from ttts_noise2noise_and_wedge_filling._loss import (
    _fourier_weighted_mse,
    _MissingWedgeLoss,
)
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _measured_mask,
    _rotate_cube,
    _wedge_filling_rotations,
)

TILT_RANGES = [(-60, 60), (-69, 45)]


@pytest.mark.parametrize("tilt_angle", [-50, 0, 20, 60])
def test_measured_mask_holds_the_slice_of_each_tilt(tilt_angle):
    """Tilting by `Ry(angle)` and projecting along z measures the plane kz' = 0."""
    n = 32
    angle = torch.deg2rad(torch.tensor(float(tilt_angle)))
    in_plane = torch.tensor([torch.sin(angle), 0.0, torch.cos(angle)])
    assert abs((Ry(tilt_angle)[:3, :3] @ in_plane)[0]) < 1e-6

    kz, ky, kx = torch.round(10 * in_plane).int().tolist()
    nearest = float(torch.rad2deg(torch.atan2(torch.tensor(kz), torch.tensor(kx))))
    just_around = _measured_mask((n, n, n), (nearest - 1, nearest + 1))
    mirrored = _measured_mask((n, n, n), (-nearest - 1, -nearest + 1))
    assert just_around[kz, ky, kx]
    assert mirrored[kz, ky, kx] == (tilt_angle == 0)


@pytest.mark.parametrize("n", [15, 16])
@pytest.mark.parametrize("tilt_range", TILT_RANGES)
def test_masking_is_a_projection(n, tilt_range):
    """Masking twice changes nothing, also at the Nyquist frequency."""
    volume = torch.rand((n, n, n), dtype=torch.float64)
    mask = _measured_mask((n, n, n), tilt_range)
    masked = _apply_fourier_filter(volume, mask)
    assert not torch.allclose(masked, volume)
    assert torch.allclose(_apply_fourier_filter(masked, mask), masked, atol=1e-12)


@pytest.mark.parametrize("n", [15, 16])
@pytest.mark.parametrize("tilt_range", TILT_RANGES)
def test_rotated_mask_matches_rotated_volume(n, tilt_range):
    volume = torch.rand((2, n, n, n), dtype=torch.float64)
    masked = _apply_fourier_filter(volume, _measured_mask((n, n, n), tilt_range))
    for rotation in _wedge_filling_rotations():
        rotated_mask = _measured_mask((n, n, n), tilt_range, rotation)
        expected = _apply_fourier_filter(_rotate_cube(volume, rotation), rotated_mask)
        assert torch.allclose(_rotate_cube(masked, rotation), expected, atol=1e-12)


def test_patches_from_train_network_keep_the_wedge_in_place():
    """However patches are augmented, their wedge is where the loss expects it."""
    mask = _measured_mask((16, 16, 16), (-69, 45))
    volume = _apply_fourier_filter(torch.rand((16, 16, 16)), mask)
    seen = []

    def loss_function(predict, pairs, generator):
        seen.append(pairs.inputs)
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
    patches = torch.cat(seen)
    assert len(torch.unique(patches, dim=0)) > 1
    assert torch.allclose(_apply_fourier_filter(patches, mask), patches, atol=1e-5)


def test_rotate_cube_is_an_active_rotation():
    """A voxel at `r` from the centre ends up at `R @ r`."""
    offset = torch.tensor([1.0, 2.0, 3.0])
    volume = torch.zeros((9, 9, 9))
    volume[tuple((offset + 4).int())] = 1
    for rotation in _wedge_filling_rotations():
        rotated = _rotate_cube(volume, rotation)
        assert rotated[tuple((rotation @ offset + 4).int())] == 1


def test_wedge_filling_rotations_measure_part_of_the_wedge():
    rotations = _wedge_filling_rotations()
    assert len(torch.unique(rotations, dim=0)) == 20
    assert torch.allclose(torch.linalg.det(rotations), torch.ones(20))
    shape = (16, 16, 16)
    wedge = ~_measured_mask(shape, (-60, 60))
    for rotation in rotations:
        assert (_measured_mask(shape, (-60, 60), rotation) & wedge).any()


@pytest.mark.parametrize("n", [7, 8])
def test_fourier_weighted_mse_with_equal_weights_is_mse(n):
    predictions, targets = torch.rand((2, 3, 1, n, n, n), dtype=torch.float64)
    weights = torch.full((3, 1, n, n, n // 2 + 1), 5.0)
    loss = _fourier_weighted_mse(predictions, targets, weights)
    assert float(loss) == pytest.approx(float(((predictions - targets) ** 2).mean()))


def test_missing_wedge_loss_ignores_the_wedge_of_the_target():
    """What the other half holds in its missing wedge can't affect training."""
    config = MissingWedgeConfig(patch_sidelength=8, depth=2, base_channels=4)
    ctf = TomogramCTF(pixel_spacing=6.5, defocus_um=4.5, phase_flipped=False)
    loss_function = _MissingWedgeLoss(
        TILT_RANGES, [ctf] * 2, config, torch.device("cpu")
    )
    network = UNet(ndim=3, depth=2, base_channels=4)
    inputs, targets, wedge_content = torch.rand((3, 4, 1, 8, 8, 8))
    image_indices = torch.tensor([0, 1, 1, 0])
    measured = torch.stack(
        [_measured_mask((8, 8, 8), TILT_RANGES[i]) for i in image_indices]
    )[:, None]
    # the noise added to the inputs is made from the targets, so leave it out
    loss_function._wedge_noise = lambda pairs: torch.zeros_like(pairs.inputs)

    def loss(targets):
        pairs = PatchPairs(inputs, targets, image_indices)
        generator = torch.Generator().manual_seed(0)
        return float(loss_function(network, pairs, generator).detach())

    in_wedge = _apply_fourier_filter(wedge_content, ~measured)
    assert loss(targets + in_wedge) == pytest.approx(loss(targets), rel=1e-5)
    outside_wedge = _apply_fourier_filter(wedge_content, measured)
    assert loss(targets + outside_wedge) != pytest.approx(loss(targets), rel=1e-3)
