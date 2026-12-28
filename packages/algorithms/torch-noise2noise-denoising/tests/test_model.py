import torch

from torch_noise2noise_denoising import (
    Noise2NoiseConfig,
    Noise2NoiseModel,
    UNet,
    denoise_volume_3d,
)


def test_save_load_roundtrip(tmp_path):
    config = Noise2NoiseConfig(patch_sidelength=8, depth=2, base_channels=4)
    model = Noise2NoiseModel(
        network=UNet(ndim=3, depth=2, base_channels=4).eval(),
        config=config,
        mean=0.25,
        std=1.5,
    )
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = Noise2NoiseModel.load(path)

    assert loaded.config == config
    assert (loaded.ndim, loaded.mean, loaded.std) == (3, 0.25, 1.5)
    assert not loaded.network.training
    volume = torch.rand((12, 16, 20))
    assert torch.equal(
        denoise_volume_3d(volume, loaded), denoise_volume_3d(volume, model)
    )
