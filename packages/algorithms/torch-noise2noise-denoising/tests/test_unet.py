import pytest
import torch

from torch_noise2noise_denoising import UNet
from torch_noise2noise_denoising.unet import _move_unet, _run_unet


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("residual", [False, True])
def test_unet_2d_preserves_shape(depth, residual):
    network = UNet(ndim=2, depth=depth, base_channels=4, residual=residual)
    x = torch.rand((2, 1, 32, 48))
    assert network(x).shape == x.shape


@pytest.mark.parametrize("depth", [1, 2])
def test_unet_3d_preserves_shape(depth):
    network = UNet(ndim=3, depth=depth, base_channels=4)
    x = torch.rand((2, 1, 8, 16, 24))
    assert network(x).shape == x.shape


def test_unet_rejects_indivisible_shape():
    network = UNet(ndim=2, depth=2, base_channels=4)
    with pytest.raises(ValueError, match="divisible"):
        network(torch.rand((1, 1, 30, 32)))


@pytest.mark.parametrize("kwargs", [{"ndim": 4}, {"ndim": 2, "depth": 0}])
def test_unet_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        UNet(**kwargs)


def test_unet_residual_with_zero_output_is_identity():
    network = UNet(ndim=2, depth=2, base_channels=4, residual=True)
    torch.nn.init.zeros_(network.output.weight)
    torch.nn.init.zeros_(network.output.bias)
    x = torch.rand((1, 1, 16, 16))
    assert torch.equal(network(x), x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("mixed_precision", [False, True])
def test_unet_gives_the_same_output_on_a_gpu(ndim, mixed_precision):
    """Neither the memory layout nor bfloat16 changes what the network computes."""
    network = UNet(ndim=ndim, depth=2, base_channels=4)
    x = torch.rand((2, 1) + (16,) * ndim)
    expected = _run_unet(network, x, mixed_precision)
    on_gpu = _run_unet(
        _move_unet(network, torch.device("cuda")), x.cuda(), mixed_precision
    )
    assert expected.dtype == on_gpu.dtype == torch.float32
    tolerance = 0.02 if mixed_precision else 1e-5
    assert torch.allclose(on_gpu.cpu(), expected, atol=tolerance)
