import pytest
import torch

from torch_denoise import (
    MissingWedgeConfig,
    Noise2NoiseConfig,
    Noise2NoiseModel,
    TomogramCTF,
    UNet,
    denoise_volume_3d,
    fill_missing_wedge_3d,
)


@pytest.mark.parametrize(
    ("config_class", "corrects_ctf"),
    [
        (Noise2NoiseConfig, False),
        (MissingWedgeConfig, False),
        (MissingWedgeConfig, True),
    ],
)
def test_save_load_roundtrip(tmp_path, config_class, corrects_ctf):
    config = config_class(patch_sidelength=8, depth=2, base_channels=4)
    model = Noise2NoiseModel(
        network=UNet(ndim=3, depth=2, base_channels=4).eval(),
        config=config,
        mean=0.25,
        std=1.5,
        corrects_ctf=corrects_ctf,
    )
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = Noise2NoiseModel.load(path)

    assert type(loaded.config) is config_class
    assert loaded.config == config
    assert (loaded.ndim, loaded.mean, loaded.std) == (3, 0.25, 1.5)
    assert loaded.corrects_ctf == corrects_ctf
    assert not loaded.network.training
    volume = torch.rand((12, 16, 20))
    ctf = TomogramCTF(pixel_spacing=6.5, defocus_um=4.5, phase_flipped=False)

    def apply(model):
        if model.fills_missing_wedge:
            return fill_missing_wedge_3d(
                volume, model, tilt_range=(-60, 60), ctf=ctf if corrects_ctf else None
            )
        return denoise_volume_3d(volume, model)

    assert torch.equal(apply(loaded), apply(model))
