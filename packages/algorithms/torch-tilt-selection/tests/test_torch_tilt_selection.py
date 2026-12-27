import h5py
import numpy as np
import pytest
import torch

from torch_tilt_selection import _select, score_tilts, select_tilts
from torch_tilt_selection._model import TiltSelectionNetwork, load_weights


def synthetic_tilts() -> torch.Tensor:
    """A reference, a good tilt, a low contrast one and a partly blocked one."""
    rng = np.random.RandomState(0)
    y, x = np.mgrid[:1584, :1872] / 1600
    scene = np.sin(9 * x + 4 * y) + np.cos(13 * y * x)
    noise = rng.standard_normal((4, 1584, 1872))
    tilts = [
        scene + 2 * noise[0],
        0.7 * scene + 2 * noise[1],
        0.15 * scene + 2 * noise[2],
        np.where(x < 0.3, -4, scene) + 2 * noise[3],
    ]
    return torch.from_numpy(np.stack(tilts).astype(np.float32))


class MeanDifference(torch.nn.Module):
    """Stand-in network: scores an image by its similarity to the reference."""

    def encode(self, images):
        return images.flatten(1)

    def compare(self, reference, features):
        return torch.exp(-(reference - features).abs().mean(dim=-1))


@pytest.fixture
def stand_in(monkeypatch):
    monkeypatch.setattr(_select, "load_model", lambda device: MeanDifference())


def write_keras_weights(model: TiltSelectionNetwork, path) -> None:
    """Write the network's weights in the layout of easymode's `tilt.h5`."""

    def name(prefix, i):
        return f"{prefix}_{i}" if i else prefix

    modules = list(model.modules())
    convs = [m for m in modules if isinstance(m, torch.nn.Conv2d)]
    norms = [m for m in modules if isinstance(m, torch.nn.BatchNorm2d)]
    linears = [m for m in modules if isinstance(m, torch.nn.Linear)]
    with h5py.File(path, "w") as f:
        for i, m in enumerate(convs):
            group = f"encoder/{name('conv2d', i)}"
            f[f"{group}/kernel:0"] = m.weight.detach().permute(2, 3, 1, 0).numpy()
            f[f"{group}/bias:0"] = m.bias.detach().numpy()
        for i, m in enumerate(norms):
            group = f"encoder/{name('batch_normalization', i)}"
            f[f"{group}/gamma:0"] = m.weight.detach().numpy()
            f[f"{group}/beta:0"] = m.bias.detach().numpy()
            f[f"{group}/moving_mean:0"] = m.running_mean.numpy()
            f[f"{group}/moving_variance:0"] = m.running_var.numpy()
        for i, m in enumerate(linears):
            group = f"{name('dense', i)}/{name('dense', i)}"
            f[f"{group}/kernel:0"] = m.weight.detach().T.numpy()
            f[f"{group}/bias:0"] = m.bias.detach().numpy()


def test_load_weights(tmp_path):
    source, target = TiltSelectionNetwork(), TiltSelectionNetwork()
    with torch.no_grad():
        for tensor in source.state_dict().values():
            if tensor.is_floating_point():
                tensor.uniform_()
    write_keras_weights(source, tmp_path / "tilt.h5")
    load_weights(target, tmp_path / "tilt.h5")
    for key, value in source.state_dict().items():
        if not key.endswith("num_batches_tracked"):
            assert torch.equal(target.state_dict()[key], value), key


@pytest.mark.parametrize("height", [160, 170])
def test_binning_preserves_low_frequencies(height):
    """Sizes that are not a multiple of 16 must not add fringes (easymode 1.2.10)."""
    y, x = torch.meshgrid(*(torch.arange(160) for _ in range(2)), indexing="ij")
    wave = torch.cos(2 * torch.pi * (2 * x + y) / 160)
    image = torch.zeros(height, 160)
    image[:160] = wave
    binned = _select._bin(image, 16)
    torch.testing.assert_close(binned, wave[::16, ::16], atol=1e-5, rtol=0)


def test_binned_input_is_binned_less(stand_in):
    image = torch.randn(480, 640)
    assert _select._bin(image, 16).shape == (30, 40)
    images = image.expand(3, -1, -1)
    with pytest.raises(ValueError, match="binned more than 16x"):
        score_tilts(images, 20.0, detector_pixel_spacing=1.0, device="cpu")
    # 4x binned images give the same network input as the unbinned ones
    tilts = torch.randn(3, 480, 640)
    binned = torch.stack([_select._bin(tilt, 4) for tilt in tilts])
    torch.testing.assert_close(
        score_tilts(binned, 4.0, detector_pixel_spacing=1.0, device="cpu"),
        score_tilts(tilts, 1.0, device="cpu"),
        atol=1e-2,
        rtol=0,
    )


@pytest.mark.parametrize("reference_index", [None, 0, -1])
def test_select_tilts(stand_in, reference_index):
    images = torch.randn(1, 160, 192).repeat(5, 1, 1)
    images[1] = torch.randn(160, 192)
    scores, keep = select_tilts(
        images.double(), 1.0, reference_index=reference_index, device="cpu"
    )
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores[[0, 2, 3, 4]], torch.ones(4))
    assert keep.tolist() == [True, False, True, True, True]
    # nothing passes a threshold of 1, but the reference is kept
    _, keep = select_tilts(
        images, 1.0, threshold=1.0, reference_index=reference_index, device="cpu"
    )
    assert keep.nonzero().flatten().tolist() == [
        2 if reference_index is None else reference_index % 5
    ]


@pytest.mark.parametrize(
    "shape, kwargs, message",
    [
        ((64, 64), {}, "images must be"),
        ((3, 64, 64), {"tta": 0}, "tta must be"),
        ((3, 64, 64), {"tta": 9}, "tta must be"),
    ],
)
def test_invalid_input(stand_in, shape, kwargs, message):
    with pytest.raises(ValueError, match=message):
        score_tilts(torch.zeros(shape), 1.0, device="cpu", **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize(
    "tta, expected",
    [
        (1, [0.999997, 0.999991, 0.332200, 0.001315]),
        (8, [0.999996, 0.999987, 0.674156, 0.003013]),
    ],
)
def test_matches_easymode(tta, expected):
    """Compare with easymode 1.2.10 (TensorFlow 2.15); downloads the weights.

    The expected values are `TiltSelectionJob.predict_tta()` of these images after
    `TiltSelectionJob.preprocess()`. The binned images are 99 x 117 pixels: at even
    sizes the Nyquist terms are treated differently, which changes scores slightly.
    """
    scores = score_tilts(
        synthetic_tilts(), 1.0, reference_index=0, tta=tta, device="cpu"
    )
    torch.testing.assert_close(scores, torch.tensor(expected), atol=2e-5, rtol=0)
