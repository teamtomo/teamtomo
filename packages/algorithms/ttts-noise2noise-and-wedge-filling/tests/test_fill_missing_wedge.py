import pytest
import torch
from torch_noise2noise import (
    Noise2NoiseConfig,
    Noise2NoiseModel,
    UNet,
    denoise_volume_3d,
)

from ttts_noise2noise_and_wedge_filling import (
    MissingWedgeConfig,
    MissingWedgeModel,
    fill_missing_wedge_3d,
)
from ttts_noise2noise_and_wedge_filling._ctf import _transfer_function
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _edge_beams,
    _measured_mask,
)

OPTIONS = {"pixel_spacing": 6.5, "phase_flipped": True}


def _model(identity=False, model_class=MissingWedgeModel):
    config = model_class.config_class(
        patch_sidelength=16, depth=2, base_channels=4, residual=identity
    )
    network = UNet(ndim=3, depth=2, base_channels=4, residual=identity)
    if identity:
        torch.nn.init.zeros_(network.output.weight)
        torch.nn.init.zeros_(network.output.bias)
    return model_class(network=network.eval(), config=config, mean=0.5, std=2.0)


def test_network_never_sees_the_wedge_of_the_input(make_tilt_series):
    model = _model(identity=True)
    seen = []
    model.network.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    volume = torch.rand((2, 20, 24, 40))
    tilt_series = make_tilt_series(-69, 45)
    filled = fill_missing_wedge_3d(volume, model, tilt_series, **OPTIONS)
    assert filled.shape == volume.shape
    wedge = ~_measured_mask((16, 16, 16), _edge_beams(tilt_series))
    inputs = torch.cat(seen)
    assert inputs.std() > 0.1
    assert torch.allclose(
        _apply_fourier_filter(inputs, wedge), torch.zeros_like(inputs), atol=1e-5
    )


@pytest.mark.parametrize("phase_flipped", [True, False])
def test_phases_are_flipped_unless_already_flipped(make_tilt_series, phase_flipped):
    tilt_series = make_tilt_series()
    signal = torch.rand((16, 16, 16))
    transfer = _transfer_function((16, 16, 16), tilt_series, 6.5, phase_flipped)
    assert (transfer.min() < 0) == (not phase_flipped)
    volume = _apply_fourier_filter(signal, transfer)
    filled = fill_missing_wedge_3d(
        volume,
        _model(identity=True),
        tilt_series,
        pixel_spacing=6.5,
        phase_flipped=phase_flipped,
        overlap=0,
    )
    measured = _measured_mask((16, 16, 16), _edge_beams(tilt_series))
    expected = _apply_fourier_filter(signal, transfer.abs() * measured)
    assert torch.allclose(filled, expected, atol=1e-5)


def test_overlap_defaults_to_half_a_patch(make_tilt_series):
    volume, model = torch.rand((24, 24, 24)), _model()
    default, half = (
        fill_missing_wedge_3d(
            volume, model, make_tilt_series(), overlap=overlap, **OPTIONS
        )
        for overlap in (None, 8)
    )
    assert torch.equal(default, half)


def test_models_only_work_with_the_function_made_for_them(make_tilt_series):
    volume = torch.rand((16, 16, 16))
    with pytest.raises(TypeError, match="MissingWedgeModel"):
        denoise_volume_3d(volume, _model())
    with pytest.raises(TypeError, match="Noise2NoiseModel"):
        fill_missing_wedge_3d(
            volume,
            _model(model_class=Noise2NoiseModel),
            make_tilt_series(),
            **OPTIONS,
        )


def test_save_load_roundtrip(make_tilt_series, tmp_path):
    model = _model()
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = MissingWedgeModel.load(path)
    assert type(loaded) is MissingWedgeModel
    assert type(loaded.config) is MissingWedgeConfig
    assert loaded.config == model.config
    volume = torch.rand((12, 16, 20))
    expected, filled = (
        fill_missing_wedge_3d(volume, m, make_tilt_series(), **OPTIONS)
        for m in (model, loaded)
    )
    assert torch.equal(filled, expected)


@pytest.mark.parametrize(
    ("saved", "loaded"),
    [(MissingWedgeModel, Noise2NoiseModel), (Noise2NoiseModel, MissingWedgeModel)],
)
def test_load_rejects_the_other_kind_of_model(tmp_path, saved, loaded):
    path = tmp_path / "model.pt"
    _model(model_class=saved).save(path)
    with pytest.raises(ValueError, match=f"holds a {saved.__name__}"):
        loaded.load(path)


def test_config_keeps_noise2noise_defaults_it_does_not_change():
    wedge, noise2noise = (
        config.model_dump() for config in (MissingWedgeConfig(), Noise2NoiseConfig())
    )
    changed = {name for name in noise2noise if wedge[name] != noise2noise[name]}
    assert changed == {"patch_sidelength", "batch_size", "n_steps"}
