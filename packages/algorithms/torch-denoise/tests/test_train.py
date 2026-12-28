import pydantic
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from torch_denoise import (
    MissingWedgeConfig,
    Noise2NoiseConfig,
    Noise2NoiseModel,
    TomogramCTF,
    UNet,
    train_missing_wedge_3d,
    train_noise2noise_2d,
    train_noise2noise_3d,
)

TINY_CONFIG = Noise2NoiseConfig(
    patch_sidelength=8,
    batch_size=4,
    n_steps=6,
    depth=2,
    base_channels=4,
    validation_fraction=0.25,
    validation_interval=3,
    n_validation_patches=8,
)
TINY_WEDGE_CONFIG = MissingWedgeConfig(**TINY_CONFIG.model_dump())
CTF = TomogramCTF(pixel_spacing=6.5, defocus_um=4.5, phase_flipped=False)


def _noisy_halves(shape, n=1):
    signal = torch.rand((n, *shape))
    return signal + torch.randn_like(signal), signal + torch.randn_like(signal)


def test_train_noise2noise_2d_reports_progress():
    a, b = _noisy_halves((32, 40), n=2)
    calls = []
    model = train_noise2noise_2d(
        a, b, config=TINY_CONFIG, callback=lambda *args: calls.append(args)
    )
    assert isinstance(model, Noise2NoiseModel)
    assert model.ndim == 2
    assert not model.network.training
    assert [step for step, _, _ in calls] == [3, 6]
    assert all(isinstance(validation, float) for _, _, validation in calls)


def test_train_noise2noise_3d_from_sequence():
    a, b = _noisy_halves((16, 16, 40))
    model = train_noise2noise_3d([a[0]], [b[0]], config=TINY_CONFIG)
    assert model.ndim == 3
    joint = torch.cat([a, b])
    assert model.mean == pytest.approx(float(joint.mean()), rel=1e-4)
    assert model.std == pytest.approx(float(joint.std(correction=0)), rel=1e-4)


@pytest.mark.parametrize("ctf", [None, CTF, [CTF, CTF]])
def test_train_missing_wedge_3d_reports_progress(ctf):
    a, b = _noisy_halves((16, 16, 40), n=2)
    calls = []
    model = train_missing_wedge_3d(
        a,
        b,
        tilt_range=[(-60, 60), (-69, 45)],
        config=TINY_WEDGE_CONFIG,
        callback=lambda *args: calls.append(args),
        ctf=ctf,
    )
    assert model.fills_missing_wedge
    assert model.corrects_ctf == (ctf is not None)
    assert [step for step, _, _ in calls] == [3, 6]


@pytest.mark.parametrize(
    "tilt_range", [(60, -60), (-60, 100), [(-60, 60)] * 3, (-60, 0, 60)]
)
def test_train_missing_wedge_3d_rejects_invalid_tilt_range(tilt_range):
    a, b = _noisy_halves((16, 16, 40), n=2)
    with pytest.raises(ValueError, match="tilt range"):
        train_missing_wedge_3d(a, b, tilt_range, config=TINY_WEDGE_CONFIG)


def test_train_missing_wedge_3d_rejects_wrong_number_of_ctfs():
    a, b = _noisy_halves((16, 16, 40), n=2)
    with pytest.raises(ValueError, match="CTF"):
        train_missing_wedge_3d(a, b, (-60, 60), config=TINY_WEDGE_CONFIG, ctf=[CTF] * 3)


@pytest.mark.parametrize("fill_wedge", [False, True])
def test_training_is_deterministic_given_seed(fill_wedge):
    a, b = _noisy_halves((16, 16, 40))

    def train():
        if fill_wedge:
            return train_missing_wedge_3d(a, b, (-60, 60), config=TINY_WEDGE_CONFIG)
        return train_noise2noise_3d(a, b, config=TINY_CONFIG)

    models = [train() for _ in range(2)]
    states = [model.network.state_dict() for model in models]
    assert all(torch.equal(states[0][name], states[1][name]) for name in states[0])


def test_training_without_validation():
    a, b = _noisy_halves((16, 16))
    config = TINY_CONFIG.model_copy(update={"validation_fraction": 0})
    calls = []
    train_noise2noise_2d(a, b, config=config, callback=lambda *args: calls.append(args))
    assert [validation for _, _, validation in calls] == [None, None]


def test_training_returns_the_running_average_of_the_weights():
    a, b = _noisy_halves((16, 16))

    def train(n_steps, averaging_decay):
        config = TINY_CONFIG.model_copy(
            update={
                "n_steps": n_steps,
                "averaging_decay": averaging_decay,
                "learning_rate": 0.01,
                "validation_fraction": 0,
            }
        )
        model = train_noise2noise_2d(a, b, config=config)
        return parameters_to_vector(model.network.parameters())

    with torch.random.fork_rng():
        torch.manual_seed(TINY_CONFIG.seed)
        network = UNet(ndim=2, depth=2, base_channels=4)
    expected = parameters_to_vector(network.parameters())
    for step in (1, 2, 3):
        weights = train(n_steps=step, averaging_decay=0)
        decay = min(0.2, step / (step + 10))
        expected = decay * expected + (1 - decay) * weights
    assert torch.allclose(train(n_steps=3, averaging_decay=0.2), expected, atol=1e-6)
    assert not torch.allclose(weights, expected, atol=1e-3)


def test_training_rejects_mismatched_halves():
    with pytest.raises(ValueError, match="same shape"):
        train_noise2noise_2d(
            torch.rand((32, 40)), torch.rand((32, 32)), config=TINY_CONFIG
        )
    with pytest.raises(ValueError, match="images"):
        train_noise2noise_2d(
            torch.rand((2, 32, 40)), torch.rand((32, 40)), config=TINY_CONFIG
        )


def test_config_rejects_patch_indivisible_by_depth():
    with pytest.raises(pydantic.ValidationError):
        Noise2NoiseConfig(patch_sidelength=20, depth=3)
