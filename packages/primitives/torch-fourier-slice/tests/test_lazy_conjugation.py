"""Lazily conjugated / negated tensors through the Mojo kernels.

``x.conj()`` only sets a bit on the tensor, and so does the cotangent autograd
hands back for a loss like ``(out.conj() * target).real.sum()`` (a
cross-correlation). The kernels read a tensor's memory through its raw address,
so the Python layer must resolve the bit first; the results must equal the
torch reference's, which never looks at the memory.
"""

import pytest
import torch
from _ops import (
    DEVICES,
    OPS,
    assert_close,
    gradients,
    op_inputs,
    requires_mojo,
    run_op,
    targets_like,
)

import torch_fourier_slice
from torch_fourier_slice import reference

pytestmark = requires_mojo

# the complex input of each operator
COMPLEX_INPUT = {
    "extract_central_slices_rfft_3d": "volume_rfft",
    "extract_central_lines_rfft_3d": "volume_rfft",
    "extract_central_lines_rfft_2d": "image_rfft",
    "insert_central_slices_rfft_3d": "image_rfft",
    "insert_central_lines_rfft_3d": "lines",
    "insert_central_lines_rfft_2d": "lines",
}


def _lazy_negative(x: torch.Tensor) -> torch.Tensor:
    """``x`` itself, as a view with the negative bit set (its memory holds ``-x``)."""
    lazy = torch.complex(torch.zeros_like(x), -x).conj().imag
    assert lazy.is_neg()
    assert torch.equal(lazy, x)
    return lazy


def _cross_correlation(outputs, targets) -> torch.Tensor:
    """``sum Re[conj(output) target]``: its cotangents carry the conjugate bit."""
    return sum(
        ((o.conj() * t).real.sum() if o.is_complex() else (o * t).sum())
        for o, t in zip(outputs, targets, strict=True)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPS)
def test_lazily_conjugated_input(name, device):
    """A ``.conj()`` view as the complex input gives the reference's result."""
    tensors, static = op_inputs(name, device)
    key = COMPLEX_INPUT[name]
    lazy = {**tensors, key: tensors[key].conj()}
    assert lazy[key].is_conj()
    resolved = {**tensors, key: tensors[key].conj().resolve_conj()}

    outputs = run_op(torch_fourier_slice, name, lazy, static)
    for out, same, expected in zip(
        outputs,
        run_op(torch_fourier_slice, name, resolved, static),
        run_op(reference, name, lazy, static),
        strict=True,
    ):
        assert_close(out, expected, rtol=1e-5)
        if device == "cpu" and name.startswith("extract"):
            # a gather is deterministic: resolving the bit by hand changes nothing
            assert torch.equal(out, same)
        else:
            assert_close(out, same, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPS)
def test_lazily_conjugated_cotangent(name, device):
    """Backward of a cross-correlation loss: every gradient equals the reference's."""
    tensors, static = op_inputs(name, device)
    targets = targets_like(run_op(reference, name, tensors, static))

    def loss(outputs):
        return _cross_correlation(outputs, targets)

    expected = gradients(reference, name, tensors, static, loss)
    actual = gradients(torch_fourier_slice, name, tensors, static, loss)
    for key in tensors:
        assert_close(actual[key], expected[key], rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPS)
def test_lazily_negated_real_inputs(name, device):
    """Real inputs with the negative bit set (``z.conj().imag`` is one)."""
    tensors, static = op_inputs(name, device)
    lazy = {
        key: value if value.is_complex() else _lazy_negative(value)
        for key, value in tensors.items()
    }
    for out, expected in zip(
        run_op(torch_fourier_slice, name, lazy, static),
        run_op(reference, name, tensors, static),
        strict=True,
    ):
        assert_close(out, expected, rtol=1e-5)
