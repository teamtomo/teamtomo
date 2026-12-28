import pytest
import torch
import torch.nn.functional as F

from torch_denoise import (
    MissingWedgeConfig,
    Noise2NoiseConfig,
    Noise2NoiseModel,
    TomogramCTF,
    UNet,
    denoise_image_2d,
    denoise_volume_3d,
    fill_missing_wedge_3d,
)
from torch_denoise._ctf import _transfer_function
from torch_denoise._wedge import _apply_fourier_filter, _measured_mask
from torch_denoise.denoise import _reflect_pad


def _model(ndim, identity=False, config_class=Noise2NoiseConfig):
    config = config_class(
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


def test_fill_missing_wedge_3d_masks_the_wedge_of_the_input():
    """The network never sees what a volume holds in its missing wedge."""
    model = _model(3, identity=True, config_class=MissingWedgeConfig)
    seen = []
    model.network.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    volume = torch.rand((2, 20, 24, 40))
    filled = fill_missing_wedge_3d(volume, model, tilt_range=(-69, 45))
    assert filled.shape == volume.shape
    wedge = ~_measured_mask((16, 16, 16), (-69, 45))
    inputs = torch.cat(seen)
    assert inputs.std() > 0.1
    assert torch.allclose(
        _apply_fourier_filter(inputs, wedge), torch.zeros_like(inputs), atol=1e-5
    )


@pytest.mark.parametrize("phase_flipped", [True, False])
def test_fill_missing_wedge_3d_flips_phases_unless_already_flipped(phase_flipped):
    ctf = TomogramCTF(pixel_spacing=6.5, defocus_um=4.5, phase_flipped=phase_flipped)
    model = _model(3, identity=True, config_class=MissingWedgeConfig)
    model.corrects_ctf = True
    signal = torch.rand((16, 16, 16))
    transfer = _transfer_function((16, 16, 16), ctf, correct_below_first_peak=True)
    volume = _apply_fourier_filter(signal, transfer)
    filled = fill_missing_wedge_3d(volume, model, (-60, 60), overlap=0, ctf=ctf)
    measured = _measured_mask((16, 16, 16), (-60, 60))
    expected = _apply_fourier_filter(signal, transfer.abs() * measured)
    assert torch.allclose(filled, expected, atol=1e-5)


@pytest.mark.parametrize("corrects_ctf", [True, False])
def test_fill_missing_wedge_3d_needs_the_ctf_if_the_model_corrects_it(corrects_ctf):
    ctf = TomogramCTF(pixel_spacing=6.5, defocus_um=4.5, phase_flipped=True)
    model = _model(3, config_class=MissingWedgeConfig)
    model.corrects_ctf = corrects_ctf
    with pytest.raises(ValueError, match="CTF"):
        fill_missing_wedge_3d(
            torch.rand((16, 16, 16)),
            model,
            (-60, 60),
            ctf=None if corrects_ctf else ctf,
        )


def test_denoise_rejects_model_trained_for_the_other_task():
    volume = torch.rand((16, 16, 16))
    with pytest.raises(ValueError, match="fill_missing_wedge_3d"):
        denoise_volume_3d(volume, _model(3, config_class=MissingWedgeConfig))
    with pytest.raises(ValueError, match="train_missing_wedge_3d"):
        fill_missing_wedge_3d(volume, _model(3), tilt_range=(-60, 60))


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
