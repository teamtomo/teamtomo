import warnings

import _misalignment_spec as spec
import pytest
import torch
import torch.nn.functional as F
from teamtomo_mojo_utils.testing import MojoDevices
from torch._subclasses.fake_tensor import FakeTensorMode

from torch_estimate_tomogram_misalignment import MisalignmentScorer, _fused
from torch_estimate_tomogram_misalignment.model import conv3d_as_conv2d

MOJO = MojoDevices(
    lambda kind: None if kind == "cpu" else _fused.KERNELS.load_error(kind)
)
GPUS = [MOJO.param("mps"), MOJO.param("cuda")]


def frozen_model(seed=0):
    """A network with every weight random, the normalisations' too."""
    torch.manual_seed(seed)
    model = MisalignmentScorer().eval().requires_grad_(False)
    for block in model.blocks:
        block.norm.weight += 0.3 * torch.randn_like(block.norm.weight)
        block.norm.bias += 0.3 * torch.randn_like(block.norm.bias)
    return model


def patches(n, size=96, seed=1):
    """Noise with a mean and spread of its own in each patch."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, size, size, size, generator=g)
    return x * (1 + torch.arange(n)).view(-1, 1, 1, 1, 1) + 0.2


def score_and_gradient(score, x):
    x = x.detach().requires_grad_()
    s, log_precision = score(x)
    # both outputs, each with a different weight in every patch
    w = torch.arange(1.0, len(x) + 1, device=x.device)
    (s * w + log_precision * w.flip(0)).sum().backward()
    return s.detach(), log_precision.detach(), x.grad


def assert_matches(actual, expected, rtol=1e-4):
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), e, rtol=0, atol=rtol * e.abs().max().item())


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


@pytest.mark.parametrize(
    ("device", "size", "fused"),
    [
        ("cpu", 32, False),
        pytest.param("mps", 96, True, marks=MOJO.requires("mps")),
        pytest.param("mps", 32, False, marks=MOJO.requires("mps")),
        pytest.param("cuda", 96, True, marks=MOJO.requires("cuda")),
        pytest.param("cuda", 32, False, marks=MOJO.requires("cuda")),
    ],
)
def test_score_and_input_gradient_match_spec(device, size, fused):
    model, x = frozen_model(), patches(3, size)
    expected = score_and_gradient(lambda x: spec.score(model.state_dict(), x), x)
    model.to(device)
    assert _fused.use_fused_blocks(x.to(device), model.blocks) == fused
    # the kernels store activations and gradients as float16
    rtol = 3e-3 if fused else 1e-4
    assert_matches(score_and_gradient(model, x.to(device)), expected, rtol)


@pytest.mark.parametrize("device", GPUS)
def test_fused_calls_are_independent(device):
    # flips scored before one backward pass, as test-time augmentation does
    model, x = frozen_model().to(device), patches(2).to(device)

    def flips(x):
        a, b = model(x), model(x.flip(-1))
        return a[0] + b[0], a[1] + b[1]

    def one_by_one(x):
        g = [score_and_gradient(model, v) for v in (x, x.flip(-1))]
        return g[0][0] + g[1][0], g[0][1] + g[1][1], g[0][2] + g[1][2].flip(-1)

    assert_matches(
        score_and_gradient(flips, x), [v.cpu() for v in one_by_one(x)], rtol=1e-5
    )


@pytest.mark.parametrize("device", GPUS)
def test_weights_that_need_gradients_get_them(device):
    model = frozen_model().to(device).requires_grad_(True)
    model(patches(1).to(device))[0].sum().backward()
    assert model.blocks[0].conv.weight.grad.abs().max() > 0
    with torch.no_grad():
        assert _fused.use_fused_blocks(patches(1).to(device), model.blocks)


@pytest.mark.parametrize("device", GPUS)
def test_kernels_can_be_switched_off(device, monkeypatch):
    model, x = frozen_model().to(device), patches(1).to(device)
    assert _fused.use_fused_blocks(x, model.blocks)
    monkeypatch.setenv(_fused.KERNELS_ENV, "off")
    assert not _fused.use_fused_blocks(x, model.blocks)


def test_kernels_warn_on_cuda_unless_switched_off(monkeypatch):
    monkeypatch.setattr(type(_fused.KERNELS), "load_error", lambda *_: None)
    model = frozen_model()
    with FakeTensorMode():
        x = torch.empty(1, 1, 96, 96, 96, device="cuda")
    _fused._warn_untested_on_cuda.cache_clear()
    with pytest.warns(UserWarning, match=f"{_fused.KERNELS_ENV}=off"):
        assert _fused.use_fused_blocks(x, model.blocks)
    monkeypatch.setenv(_fused.KERNELS_ENV, "off")
    _fused._warn_untested_on_cuda.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not _fused.use_fused_blocks(x, model.blocks)
