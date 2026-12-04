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


@pytest.mark.parametrize("volume_rfft_shape", [(16, 16, 10), (16, 16, 8)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_rejects_non_cubic_volume(
    backend, volume_rfft_shape
):
    """The rfft width must be h // 2 + 1, as for a cube: raise otherwise."""
    volume_rfft = torch.zeros(volume_rfft_shape, dtype=torch.complex64)
    with pytest.raises(ValueError, match="rfft width"):
        backend.extract_central_slices_rfft_3d(
            volume_rfft=volume_rfft, rotation_matrices=torch.eye(3)[None]
        )


@pytest.mark.parametrize("volume_rfft_shape", [(15, 16, 9), (17, 16, 9)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_rejects_depth_not_height(
    backend, volume_rfft_shape
):
    """A volume with d != h is not cubic, even when (h, w_rfft) is square."""
    volume_rfft = torch.zeros(volume_rfft_shape, dtype=torch.complex64)
    with pytest.raises(ValueError, match="cubic volume"):
        backend.extract_central_slices_rfft_3d(
            volume_rfft=volume_rfft, rotation_matrices=torch.eye(3)[None]
        )
    with pytest.raises(ValueError, match="cubic volume"):
        backend.extract_central_slices_rfft_3d_multichannel(
            volume_rfft=volume_rfft.unsqueeze(0), rotation_matrices=torch.eye(3)[None]
        )


@pytest.mark.parametrize("volume_rfft_shape", [(15, 16, 9), (17, 16, 9)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_lines_rfft_3d_rejects_depth_not_height(
    backend, volume_rfft_shape
):
    """The central lines read the same volumes as the slices."""
    volume_rfft = torch.zeros(volume_rfft_shape, dtype=torch.complex64)
    with pytest.raises(ValueError, match="cubic volume"):
        backend.extract_central_lines_rfft_3d(
            volume_rfft, torch.tensor([[0.0, 0.0, 1.0]])
        )
