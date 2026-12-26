"""The pipelines give the same probabilities on a GPU as on the CPU."""

import pytest
import torch

from torch_segment_tomogram import _ais, _tiled

GPU_DEVICES = [
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"),
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="no MPS"
        ),
    ),
]


@pytest.fixture
def volume():
    return torch.randn(18, 40, 44, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("device", GPU_DEVICES)
@pytest.mark.parametrize("slab", [True, False])
def test_predict_ais_matches_cpu(volume, slab, device):
    """The resampling builds coordinates in float64, which MPS does not have."""

    def model(x):
        return torch.sigmoid(x if slab else x[:, 8:9])

    kwargs = {"slab": slab, "tta": 2, "tile_size": 64, "tile_overlap": 16}
    cpu = _ais.predict_ais(model, volume, 13.5, 10.0, **kwargs)
    gpu = _ais.predict_ais(model, volume.to(device), 13.5, 10.0, **kwargs)
    assert gpu.device.type == device
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_predict_tiled_matches_cpu(volume, device):
    kwargs = {"tta": 2, "tile_size": (32, 48, 48), "tile_overlap": 8}
    cpu = _tiled.predict_tiled(torch.sigmoid, volume, 7.0, 10.0, **kwargs)
    gpu = _tiled.predict_tiled(torch.sigmoid, volume.to(device), 7.0, 10.0, **kwargs)
    assert gpu.device.type == device
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-5, rtol=1e-5)
