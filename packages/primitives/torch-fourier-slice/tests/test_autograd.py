"""Tests for differentiability of, and absence of side effects in, slice extraction."""

import pytest
import torch

import torch_fourier_slice

requires_mojo = pytest.mark.skipif(
    not torch_fourier_slice.mojo_kernels_available(),
    reason="mojo package not installed / kernels failed to compile",
)

# the functions run on the Mojo kernels or the torch reference
BACKENDS = [
    pytest.param(torch_fourier_slice, marks=requires_mojo, id="mojo"),
    pytest.param(torch_fourier_slice.reference, id="reference"),
]


def _rfft_volume(n: int = 16, n_channels: int | None = None) -> torch.Tensor:
    """A volume in the rfft layout the extraction functions expect (DC at origin)."""
    shape = (n, n, n) if n_channels is None else (n_channels, n, n, n)
    volume = torch.rand(shape)
    return torch.fft.rfftn(
        torch.fft.ifftshift(volume, dim=(-3, -2, -1)), dim=(-3, -2, -1)
    )


def _extract_fn(backend, multichannel: bool):
    if multichannel:
        return backend.extract_central_slices_rfft_3d_multichannel
    return backend.extract_central_slices_rfft_3d


@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extraction_does_not_modify_rotation_matrices(backend, multichannel):
    """Extraction must not write into the caller's rotation matrices.

    It once snapped near-zero matrix elements to zero (`rot_tolerance`) in place,
    which silently zeroed elements of the caller's own array, because the
    preceding `.to(torch.float32)` is a no-op that returns the same tensor when
    the input is already float32.
    """
    rotation_matrices = torch.eye(3).expand(4, 3, 3).contiguous()
    # a legitimately tiny, non-zero element
    rotation_matrices[0, 0, 1] = 1e-12
    expected = rotation_matrices.clone()

    _extract_fn(backend, multichannel)(
        volume_rfft=_rfft_volume(n_channels=2 if multichannel else None),
        rotation_matrices=rotation_matrices,
    )

    assert torch.equal(rotation_matrices, expected)


@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extraction_accepts_rotation_matrices_requiring_grad(backend, multichannel):
    """Rotation matrices may be optimised, so they may be autograd leaves.

    An in-place write that extraction once made (the old `rot_tolerance`) raised
    "a leaf Variable that requires grad is being used in an in-place operation".
    """
    rotation_matrices = torch.eye(3).expand(4, 3, 3).contiguous().clone()
    rotation_matrices.requires_grad_(True)

    slices = _extract_fn(backend, multichannel)(
        volume_rfft=_rfft_volume(n_channels=2 if multichannel else None),
        rotation_matrices=rotation_matrices,
    )
    slices.abs().sum().backward()

    assert rotation_matrices.grad is not None
    assert torch.all(torch.isfinite(rotation_matrices.grad))


@pytest.mark.parametrize("backend", BACKENDS)
def test_project_3d_to_2d_is_differentiable_wrt_rotation_matrices(backend):
    """Gradients reach the rotation matrices through the whole projection."""
    volume = torch.rand(16, 16, 16)
    rotation_matrices = torch.eye(3).expand(3, 3, 3).contiguous().clone()
    rotation_matrices.requires_grad_(True)

    backend.project_3d_to_2d(volume, rotation_matrices).sum().backward()

    grad = rotation_matrices.grad
    assert grad is not None
    assert torch.all(torch.isfinite(grad))
    assert torch.any(grad != 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_project_3d_to_2d_is_differentiable_wrt_volume(backend):
    """Gradients reach the volume, so it can be optimised by reprojection."""
    volume = torch.rand(16, 16, 16, requires_grad=True)
    rotation_matrices = torch.eye(3).expand(3, 3, 3).contiguous()

    backend.project_3d_to_2d(volume, rotation_matrices).sum().backward()

    assert volume.grad is not None
    assert torch.all(torch.isfinite(volume.grad))
    assert torch.any(volume.grad != 0)
