import pytest
import torch
import torch.nn.functional as F

from torch_estimate_tomogram_misalignment import MisalignmentScorer
from torch_estimate_tomogram_misalignment.model import conv3d_as_conv2d


def test_parameter_count():
    # Compact3DConvNet: 6 conv+GN blocks, Linear(64, 16) + LayerNorm, two heads
    n = sum(p.numel() for p in MisalignmentScorer().parameters())
    assert n == 295_825


def test_batch_independent():
    torch.manual_seed(0)
    model = MisalignmentScorer().eval()
    x = torch.randn(4, 1, 48, 48, 48)
    with torch.no_grad():
        batched = model(x)[0]
        single = torch.cat([model(x[i : i + 1])[0] for i in range(4)])
    torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("depth", [7, 8])
def test_conv3d_as_conv2d_matches_conv3d(stride, depth):
    torch.manual_seed(0)
    x = torch.randn(2, 3, depth, 9, 10, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(5, 3, 3, 3, 3, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(5, dtype=torch.float64, requires_grad=True)
    expected = F.conv3d(x, weight, bias, stride, 1)
    actual = conv3d_as_conv2d(x, weight, bias, stride)
    torch.testing.assert_close(actual, expected)
    g = torch.randn_like(expected)
    grads = torch.autograd.grad(actual, (x, weight, bias), g)
    expected_grads = torch.autograd.grad(expected, (x, weight, bias), g)
    for a, e in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(a, e)
