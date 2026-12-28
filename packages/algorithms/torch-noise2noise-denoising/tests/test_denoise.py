import pytest
import torch
import torch.nn.functional as F

from torch_noise2noise_denoising import (
    Noise2NoiseConfig,
    Noise2NoiseModel,
    UNet,
    apply_network,
    denoise_image_2d,
    denoise_volume_3d,
)
from torch_noise2noise_denoising.denoise import _reflect_pad


def _model(ndim, identity=False):
    config = Noise2NoiseConfig(
        patch_sidelength=16, depth=2, base_channels=4, residual=identity
    )
    network = UNet(ndim=ndim, depth=2, base_channels=4, residual=identity)
    if identity:
        torch.nn.init.zeros_(network.output.weight)
        torch.nn.init.zeros_(network.output.bias)
    return Noise2NoiseModel(network=network.eval(), config=config, mean=0.5, std=2.0)


@pytest.mark.parametrize("shape", [(40, 52), (16, 16), (5, 70), (3, 23, 37)])
@pytest.mark.parametrize("overlap", [0, 4, 8])
def test_denoise_image_2d_with_identity_network_returns_input(shape, overlap):
    """Tiling, padding and blending put every pixel back where it came from."""
    image = torch.rand(shape)
    denoised = denoise_image_2d(image, _model(2, identity=True), overlap=overlap)
    assert denoised.shape == image.shape
    assert torch.allclose(denoised, image, atol=1e-5)


@pytest.mark.parametrize("shape", [(20, 30, 17), (2, 9, 16, 33)])
def test_denoise_volume_3d_with_identity_network_returns_input(shape):
    volume = torch.rand(shape)
    denoised = denoise_volume_3d(volume, _model(3, identity=True), batch_size=5)
    assert denoised.shape == volume.shape
    assert torch.allclose(denoised, volume, atol=1e-5)


def test_apply_network_prepares_normalized_patches():
    model = _model(2, identity=True)
    seen = []

    def prepare(patches):
        seen.append(patches)
        return 3 * patches

    image = torch.rand((20, 30))
    output = apply_network(image, model, ndim=2, prepare_patches=prepare)
    assert all(patches.shape[1:] == (16, 16) for patches in seen)
    assert torch.allclose(output, 3 * (image - model.mean) + model.mean, atol=1e-5)


def test_denoise_with_larger_patches():
    image = torch.rand((50, 60), dtype=torch.float64)
    denoised = denoise_image_2d(
        image, _model(2), patch_sidelength=32, overlap=12, batch_size=3
    )
    assert denoised.shape == image.shape
    assert denoised.dtype == torch.float64
    assert torch.isfinite(denoised).all()


def test_denoise_rejects_model_of_other_dimensionality():
    with pytest.raises(ValueError, match="2D"):
        denoise_volume_3d(torch.rand((16, 16, 16)), _model(2))


@pytest.mark.parametrize(
    "kwargs", [{"patch_sidelength": 18}, {"overlap": 9}, {"overlap": -1}]
)
def test_denoise_rejects_invalid_tiling(kwargs):
    with pytest.raises(ValueError):
        denoise_image_2d(torch.rand((32, 32)), _model(2), **kwargs)


def test_reflect_pad_matches_torch_for_small_pads():
    images = torch.rand((2, 7, 9))
    padded = _reflect_pad(images, [(2, 3), (4, 1)])
    expected = F.pad(images, (4, 1, 2, 3), mode="reflect")
    assert torch.equal(padded, expected)


def test_reflect_pad_handles_pads_larger_than_image():
    padded = _reflect_pad(torch.tensor([[0.0, 1.0, 2.0]]), [(0, 0), (4, 5)])
    assert padded.tolist() == [[0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1]]
    single = _reflect_pad(torch.tensor([[7.0]]), [(1, 2), (0, 0)])
    assert single.flatten().tolist() == [7, 7, 7, 7]
