"""Real-space functions: empty batches and malformed inputs, on both backends."""

import pytest
import torch

import torch_fourier_slice as tfs
from torch_fourier_slice import mojo_kernels_available
from torch_fourier_slice._backend import _loader

BACKENDS = [
    pytest.param(
        "mojo",
        marks=pytest.mark.skipif(
            not mojo_kernels_available(),
            reason="mojo package not installed / kernels failed to compile",
        ),
    ),
    "torch",
]
# skipped with the reason where there is no CUDA device, so that the `-rs`
# summary shows what a run left out
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device"
        ),
    ),
]


@pytest.fixture(params=BACKENDS)
def backend(request):
    device = request.node.callspec.params.get("device", "cpu")
    if request.param == "mojo" and device != "cpu":
        # `load_error`: a failed GPU build must skip, not warn
        error = _loader.load_error("gpu")
        if error is not None:
            summary = str(error).strip().splitlines()[0]
            pytest.skip(f"needs the Mojo GPU kernels, which are unavailable: {summary}")
    with tfs.use_backend(request.param):
        yield request.param


@pytest.mark.parametrize("device", DEVICES)
def test_projection_of_no_poses_is_empty(backend, device):
    """torch's FFTs reject an empty batch; the kernels handle one."""
    volume = torch.randn(12, 12, 12, device=device)
    volumes = torch.randn(3, 12, 12, 12, device=device)
    no_rotations = torch.empty(0, 3, 3, device=device)
    no_directions = torch.empty(0, 2, device=device)

    images = tfs.project_3d_to_2d(volume, no_rotations)
    assert images.shape == (0, 12, 12) and images.dtype == volume.dtype
    assert tfs.project_3d_to_2d_multichannel(volumes, no_rotations).shape == (
        0,
        3,
        12,
        12,
    )
    assert tfs.project_2d_to_1d(volume[0], no_directions).shape == (0, 12)
    assert tfs.project_2d_to_1d_multichannel(volumes[:, 0], no_directions).shape == (
        0,
        3,
        12,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_backprojection_of_no_images_is_zero(backend, device):
    no_rotations = torch.empty(0, 3, 3, device=device)

    volume = tfs.backproject_2d_to_3d(
        torch.empty(0, 12, 12, device=device), no_rotations
    )
    assert volume.shape == (12, 12, 12) and not volume.any()

    volumes = tfs.backproject_2d_to_3d_multichannel(
        torch.empty(0, 3, 12, 12, device=device), no_rotations
    )
    assert volumes.shape == (3, 12, 12, 12) and not volumes.any()


def test_backprojection_says_that_images_must_be_square(backend):
    """The message used to be about ``image_rfft``, which the caller never saw."""
    with pytest.raises(ValueError, match=r"images must be square.*\(2, 12, 10\)"):
        tfs.backproject_2d_to_3d(torch.zeros(2, 12, 10), torch.eye(3).expand(2, 3, 3))


def test_multichannel_weights_of_the_wrong_rank_raise_a_value_error(backend):
    """They used to fail in a transpose, with an IndexError."""
    slices = torch.zeros(2, 3, 8, 5, dtype=torch.complex64)
    lines = torch.zeros(2, 3, 5, dtype=torch.complex64)
    rotations = torch.eye(3).expand(2, 3, 3)

    with pytest.raises(ValueError, match="weights must have the shape of image_rfft"):
        tfs.insert_central_slices_rfft_3d_multichannel(
            slices, (8, 8, 8), rotations, weights=torch.ones(5)
        )
    with pytest.raises(ValueError, match="weights must have the shape of lines"):
        tfs.insert_central_lines_rfft_3d_multichannel(
            lines, (8, 8, 8), rotations[:, 0], weights=torch.ones(5)
        )
    with pytest.raises(ValueError, match="weights must have the shape of lines"):
        tfs.insert_central_lines_rfft_2d_multichannel(
            lines, (8, 8), rotations[:, 0, :2], weights=torch.ones(5)
        )
