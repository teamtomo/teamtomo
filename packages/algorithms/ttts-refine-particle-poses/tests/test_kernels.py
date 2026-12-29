import pytest
import torch

from ttts_refine_particle_poses import (
    _kernels,
    prepare_reference,
    rotation_from_vector,
    scoring,
)


@pytest.fixture(params=["mps", "cuda"])
def device(request):
    if not getattr(torch, request.param).is_available():
        pytest.skip(f"no {request.param} device")
    return torch.device(request.param)


def test_correlate_matches_torch(device):
    torch.manual_seed(0)
    n, r, t, b = 3, 4, 5, 24
    reference = prepare_reference(torch.randn(b, b, b))
    poses = rotation_from_vector(torch.randn(n, r, t, 3) * 90)
    dft = torch.fft.rfftn(torch.randn(n, t, b, b), dim=(-2, -1))
    transfer = torch.randn(dft.shape)
    # as in `extract_particle_images`: nothing at or beyond Nyquist
    frequency = torch.fft.fftfreq(b)[:, None] ** 2 + torch.fft.rfftfreq(b) ** 2
    transfer = transfer * (frequency < 0.45**2)
    args = (reference, poses, dft, transfer, torch.rand(n, t))
    expected = scoring.correlate(*args)
    result = _kernels.correlate(*(a.to(device) for a in args))
    for x, y in zip(result, expected, strict=True):
        assert torch.allclose(x.cpu(), y, atol=2e-5 * y.abs().max().item(), rtol=1e-4)


def test_sample_over_tilts_matches_torch(device):
    torch.manual_seed(0)
    maps = torch.randn(3, 4, 5, 21, 21)
    yx = 1 + torch.rand(3, 30, 5, 2) * 17
    expected = scoring.sample_over_tilts(maps, yx)
    result = _kernels.sample_over_tilts(maps.to(device), yx.to(device))
    assert torch.allclose(result.cpu(), expected, atol=1e-4)
