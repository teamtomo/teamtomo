"""Tests for differentiability of, and absence of side effects in, slice extraction."""

import pytest
import torch
from _ops import (
    DATA_INPUT,
    DEVICES,
    INSERTIONS,
    OPS,
    assert_close,
    op_inputs,
    run_op,
)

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


def _squared_norm(outputs) -> torch.Tensor:
    return sum(output.abs().pow(2).sum() for output in outputs)


@requires_mojo
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPS)
def test_modifying_the_data_in_place_before_backward_raises(name, device):
    """The pose gradients read the volume / slices again in the backward.

    The kernels read the caller's own memory, so data modified in place after
    the forward gave a silently wrong pose gradient (zero, for data zeroed).
    Saved with ``ctx.save_for_backward``, autograd's version check raises.
    """
    tensors, static = op_inputs(name, device)
    data = DATA_INPUT[name]
    leaves = {
        key: value.clone().requires_grad_(key != data) for key, value in tensors.items()
    }
    outputs = run_op(torch_fourier_slice, name, leaves, static)
    leaves[data].mul_(0.0)

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        _squared_norm(outputs).backward()


@requires_mojo
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", INSERTIONS)
def test_modifying_the_weights_in_place_before_backward_raises(name, device):
    """The weight volume's pose gradient reads the weights in the backward."""
    tensors, static = op_inputs(name, device)
    leaves = {
        key: value.clone().requires_grad_(key != "weights")
        for key, value in tensors.items()
    }
    outputs = run_op(torch_fourier_slice, name, leaves, static)
    leaves["weights"].zero_()

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        _squared_norm(outputs).backward()


@requires_mojo
@pytest.mark.parametrize("name", OPS)
def test_modifying_the_data_in_place_after_backward_is_fine(name):
    """Only a modification between the forward and the backward is an error."""
    tensors, static = op_inputs(name)
    data = DATA_INPUT[name]
    leaves = {
        key: value.clone().requires_grad_(key != data) for key, value in tensors.items()
    }
    _squared_norm(run_op(torch_fourier_slice, name, leaves, static)).backward()
    leaves[data].mul_(0.0)

    for key, leaf in leaves.items():
        if key != data:
            assert torch.all(torch.isfinite(leaf.grad))


def _leaves(tensors: dict) -> dict:
    return {key: value.clone().requires_grad_(True) for key, value in tensors.items()}


def _real_sum(outputs) -> torch.Tensor:
    return sum(output.real.sum() for output in outputs)


@requires_mojo
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("loss", [_squared_norm, _real_sum], ids=["squared", "linear"])
@pytest.mark.parametrize("name", OPS)
def test_second_order_gradient_raises(name, loss, device):
    """The kernels' gradients are not differentiable: asking for it must raise.

    Without the guard a ``create_graph=True`` gradient came back with no graph,
    and a gradient penalty silently lost its second-order part. Also for a loss
    linear in the output, whose cotangent requires no grad (which plain
    ``once_differentiable`` lets through) while the gradient w.r.t. the data
    still depends on the poses.
    """
    tensors, static = op_inputs(name, device)
    leaves = _leaves(tensors)
    outputs = run_op(torch_fourier_slice, name, leaves, static)
    grads = torch.autograd.grad(loss(outputs), list(leaves.values()), create_graph=True)

    with pytest.raises(RuntimeError, match="once_differentiable"):
        _squared_norm(grads).backward()


@requires_mojo
@pytest.mark.parametrize("name", OPS)
def test_first_order_gradient_with_create_graph(name):
    """``create_graph=True`` alone changes no first-order gradient."""
    tensors, static = op_inputs(name)
    gradients = []
    for create_graph in (False, True):
        leaves = _leaves(tensors)
        outputs = run_op(torch_fourier_slice, name, leaves, static)
        gradients.append(
            torch.autograd.grad(
                _squared_norm(outputs), list(leaves.values()), create_graph=create_graph
            )
        )
    for plain, with_graph in zip(*gradients, strict=True):
        # the same up to the summation order of the multithreaded scatter
        assert_close(with_graph.detach(), plain, rtol=1e-5)
