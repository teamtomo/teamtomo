"""Each GPU gets its own Mojo ``DeviceSession``.

A GPU entry point receives raw device addresses and a stream handle, which are
only valid in the context of the device the tensors live on. The session
selection is tested with dummy devices (it runs on any machine, also without
Mojo or a GPU); the kernels themselves on a second GPU where there is one.
"""

import types

import pytest
import torch

import torch_fourier_slice as tfs
from torch_fourier_slice import reference
from torch_fourier_slice._backend import _device, _loader


class _DummySession:
    """Stands in for the Mojo ``DeviceSession``: records the device it is for."""

    def __init__(self, device_id=0):
        self.device_id = device_id


@pytest.fixture
def dummy_sessions(monkeypatch):
    """Make the loader build `_DummySession`s, and forget them afterwards."""
    fake_kernels = types.SimpleNamespace(DeviceSession=_DummySession)
    monkeypatch.setattr(_loader, "gpu_kernels", lambda: fake_kernels)
    _loader._device_session.cache_clear()
    yield
    _loader._device_session.cache_clear()


def test_each_cuda_index_gets_its_own_session(dummy_sessions):
    sessions = {
        index: _loader.device_session(torch.device("cuda", index))
        for index in (0, 1, 3)
    }
    for index, session in sessions.items():
        assert session.device_id == index
        # cached: one session (one DeviceContext) per device for the process
        assert _loader.device_session(torch.device("cuda", index)) is session
    assert len({id(session) for session in sessions.values()}) == 3


def test_bare_cuda_uses_torchs_current_device(dummy_sessions, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    assert _device.device_index(torch.device("cuda")) == 2
    session = _loader.device_session(torch.device("cuda"))
    assert session.device_id == 2
    assert session is _loader.device_session(torch.device("cuda:2"))


def test_mps_is_device_zero(dummy_sessions):
    assert _device.device_index(torch.device("mps")) == 0
    assert _loader.device_session(torch.device("mps")).device_id == 0


# ---------------------------------------------------------------------------
# the real kernels on a second GPU
# ---------------------------------------------------------------------------

needs_two_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2 or _loader.load_error("gpu") is not None,
    reason="needs the Mojo GPU kernels and two CUDA devices",
)


def _volume_rfft_and_rotations(device):
    g = torch.Generator().manual_seed(0)
    volume = torch.randn(24, 24, 24, generator=g)
    q, _ = torch.linalg.qr(torch.randn(6, 3, 3, generator=g))
    rotations = q * torch.sign(torch.linalg.det(q))[:, None, None]
    return torch.fft.rfftn(volume).to(device), rotations.to(device)


@needs_two_gpus
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_kernels_match_reference_on_every_gpu(interpolation):
    """Alternating devices, so each launch must pick its own device's session."""
    for index in (1, 0, 1):
        device = torch.device("cuda", index)
        volume_rfft, rotations = _volume_rfft_and_rotations(device)

        slices = tfs.extract_central_slices_rfft_3d(
            volume_rfft, rotations, interpolation=interpolation
        )
        expected = reference.extract_central_slices_rfft_3d(
            volume_rfft, rotations, interpolation=interpolation
        )
        assert slices.device == device
        assert torch.allclose(slices, expected, atol=1e-5 * expected.abs().max())

        inserted, weights = tfs.insert_central_slices_rfft_3d(
            slices, (24, 24, 24), rotations, interpolation=interpolation
        )
        expected, expected_weights = reference.insert_central_slices_rfft_3d(
            slices, (24, 24, 24), rotations, interpolation=interpolation
        )
        assert inserted.device == device
        assert torch.allclose(inserted, expected, atol=1e-5 * expected.abs().max())
        assert torch.allclose(weights, expected_weights, atol=1e-5)


@needs_two_gpus
def test_gradients_match_reference_on_the_second_gpu():
    device = torch.device("cuda", 1)
    volume_rfft, rotations = _volume_rfft_and_rotations(device)

    grads = []
    for extract in (
        tfs.extract_central_slices_rfft_3d,
        reference.extract_central_slices_rfft_3d,
    ):
        volume = volume_rfft.clone().requires_grad_(True)
        poses = rotations.clone().requires_grad_(True)
        extract(volume, poses).abs().pow(2).sum().backward()
        grads.append((volume.grad, poses.grad))
    (grad_volume, grad_poses), (expected_volume, expected_poses) = grads
    assert grad_volume.device == device
    assert torch.allclose(
        grad_volume, expected_volume, atol=1e-4 * expected_volume.abs().max()
    )
    assert torch.allclose(
        grad_poses, expected_poses, atol=1e-4 * expected_poses.abs().max()
    )


@needs_two_gpus
def test_real_space_round_trip_on_the_second_gpu():
    device = torch.device("cuda", 1)
    g = torch.Generator().manual_seed(1)
    volume = torch.randn(16, 16, 16, generator=g).to(device)
    rotations = torch.eye(3, device=device)[None]

    projections = tfs.project_3d_to_2d(volume, rotations)
    expected = reference.project_3d_to_2d(volume, rotations)
    assert projections.device == device
    assert torch.allclose(projections, expected, atol=1e-4 * expected.abs().max())

    backprojected = tfs.backproject_2d_to_3d(projections, rotations)
    expected = reference.backproject_2d_to_3d(expected, rotations)
    assert backprojected.device == device
    assert torch.allclose(backprojected, expected, atol=1e-4 * expected.abs().max())
