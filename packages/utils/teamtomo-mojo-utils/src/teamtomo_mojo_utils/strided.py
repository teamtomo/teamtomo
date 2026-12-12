"""Strided tensor arguments: hand a torch tensor to a Mojo kernel without a copy.

A Mojo kernel reads torch memory through a raw address. Handing it only the
address forces every input into dense row-major float32 first (``contiguous()``,
``view_as_real``), so any transposed, sliced, stepped, expanded or channels-last
view was copied at the boundary. :func:`strided_arg` describes the tensor as it
lies instead -- address, shape and strides -- and the Mojo side
(``StridedTensor`` in ``mojo/teamtomo_strided.mojo``) indexes it in place.

How a tensor is described
-------------------------

- **Address**: of the first element, the storage offset included. On CPU and
  CUDA that is ``data_ptr()``; on MPS, whose ``data_ptr()`` is an
  ``id<MTLBuffer>``, the buffer's ``gpuAddress`` plus the offset (see
  :func:`~teamtomo_mojo_utils.gpu.device_address`).
- **Strides** are in scalars of the kernel's dtype, not bytes.
- **Complex** tensors are described as their interleaved (re, im) scalars, as
  ``torch.view_as_real`` would show them but without making that view: every
  stride doubled and a trailing axis of extent 2 and stride 1. The two parts of
  an element stay adjacent, so a kernel can load it as one 2-wide vector.
- **Lazy conjugate / negative bits** (``x.conj()``, ``x.conj().imag``) are
  flags a raw-memory reader can't see: :func:`resolved` materialises them
  (a copy, the only one left; it is what torch's own kernels do). A tensor that
  still carries one is refused by :func:`strided_arg`.
- **Expanded axes** (stride 0) are fine to read. A kernel that *writes* must not
  be handed one, nor any other layout in which two elements share memory:
  ``writable=True`` refuses those (:func:`is_non_overlapping`).
- **Negative strides** don't occur in torch (``flip`` copies, ``as_strided``
  refuses them), so they are not checked for. ``StridedTensor`` would index
  them correctly all the same (its strides are signed).
- **Rank**: the kernel's rank is a compile-time parameter. ``rank=`` pads the
  description with leading extent-1 axes (stride 0) to reach it, and
  ``inner_axis=True`` gives a real tensor an (re, im) axis of extent 1.

The dtype is not converted: a kernel is compiled for one scalar dtype, and the
caller casts beforehand (a copy, when the dtype differs).
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .gpu import device_address

#: The scalar dtype a kernel reads each tensor dtype as.
SCALAR_DTYPES: dict[torch.dtype, torch.dtype] = {
    torch.complex64: torch.float32,
    torch.complex128: torch.float64,
}


class StridedArg(NamedTuple):
    """A tensor as a Mojo kernel receives it (``StridedTensor.from_python``).

    The Mojo side reads the first three fields by position.
    """

    address: int
    """Device address of the first element (storage offset included)."""
    shape: tuple[int, ...]
    """Extents, complex tensors with a trailing axis of 2."""
    strides: tuple[int, ...]
    """Strides in scalars of :attr:`dtype` (complex: doubled, then 1)."""
    dtype: torch.dtype
    """The scalar dtype the kernel reads (float32 for complex64)."""
    device: torch.device


def resolved(t: torch.Tensor) -> torch.Tensor:
    """``t`` with its lazy conjugate / negative bits applied (no copy if unset).

    Unlike ``contiguous()`` this keeps ``t``'s layout when there is nothing to
    resolve, and ``contiguous()`` would not resolve the bits anyway.
    """
    if t.is_conj():
        t = t.resolve_conj()
    if t.is_neg():
        t = t.resolve_neg()
    return t


def is_non_overlapping(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Whether no two elements of a ``shape`` / ``strides`` layout share memory.

    Sufficient test (exact for every layout torch's views produce): ordered by
    stride, each axis must step over the whole extent of the axes below it.
    An axis of extent 1 is ignored; any other with stride 0 overlaps.
    """
    span = 1  # scalars covered by the axes seen so far
    for stride, extent in sorted(zip(strides, shape, strict=True)):
        if extent == 1:
            continue
        if stride < span:
            return False
        span = stride * (extent - 1) + span
    return True


def is_dense(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Whether a layout is a permutation of a contiguous one (no gaps, no overlap).

    ``torch.empty_like`` gives a tensor of such a layout the same strides.
    """
    expected = 1
    for stride, extent in sorted(zip(strides, shape, strict=True)):
        if extent == 1:
            continue
        if stride != expected:
            return False
        expected *= extent
    return True


def strided_arg(
    t: torch.Tensor,
    *,
    rank: int | None = None,
    writable: bool = False,
    inner_axis: bool = False,
) -> StridedArg:
    """Describe ``t`` for a kernel taking a ``StridedTensor[dtype, rank]``.

    Parameters
    ----------
    t
        The tensor, in the dtype the kernel is compiled for (complex as its
        real dtype). Lazy conjugate / negative bits must be resolved
        (:func:`resolved`); read-only inputs may be any view.
    rank
        The kernel's rank, counting the trailing (re, im) axis of a complex
        tensor. Leading extent-1 axes are added to reach it. ``None`` keeps
        ``t``'s own.
    writable
        The kernel writes ``t``: refuse a layout in which elements alias.
    inner_axis
        Give a real tensor the trailing (re, im) axis too, of extent 1, so that
        one kernel signature takes real and complex tensors alike.
    """
    if t.is_conj() or t.is_neg():
        raise ValueError(
            "strided_arg: the tensor has a lazy conjugate / negative bit, which a "
            "kernel reading its memory can't see; pass resolved(t)"
        )
    # This runs once per tensor per launch, and a small launch is bound by its
    # host path: plain tuple arithmetic, no generators.
    shape = tuple(t.shape)
    strides = t.stride()
    dtype = t.dtype
    if dtype in SCALAR_DTYPES:  # complex
        shape = (*shape, 2)
        strides = (*[2 * s for s in strides], 1)
        dtype = SCALAR_DTYPES[dtype]
    elif inner_axis:
        shape = (*shape, 1)
        strides = (*strides, 1)
    if writable and not is_non_overlapping(shape, strides):
        raise ValueError(
            f"strided_arg: a kernel can't write a tensor whose elements overlap "
            f"(shape {tuple(t.shape)}, strides {tuple(t.stride())})"
        )
    if rank is not None:
        if len(shape) > rank:
            raise ValueError(
                f"strided_arg: rank {rank} requested for a tensor of rank "
                f"{len(shape)} (shape {shape})"
            )
        pad = rank - len(shape)
        shape = (1,) * pad + shape
        strides = (0,) * pad + strides
    address = device_address(t) if t.is_mps else t.data_ptr()
    return StridedArg(address, shape, strides, dtype, t.device)
