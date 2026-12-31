"""What each kernel launch is handed: the inputs it copies, and how the rest lie.

Every decision about the memory layout of a launch's inputs is made here, so
that it can be tested on its own and the thresholds it uses live in one place.

The inputs a kernel only reads -- the image it samples, the coordinates, the
values it inserts, the gradient of the samples -- are read where they lie, at
any strides: :func:`layout_of` gives the launch's layout code and, for each input
that is not contiguous, its strides (:class:`Strided`). torch's
``is_contiguous()`` is the one definition of contiguous: the kernels never
re-derive it. The layout codes, and the layout types of each input they select,
are documented in ``_mojo/_common.mojo``.

A dense image -- a permutation of a contiguous layout, such as channels-last
-- is gathered from in place: the kernels read a channels-last pixel's channels
as one run of floats, taps in the inner loop (see "Channels-last pixels" in
``_mojo/_interp.mojo``), so in place moves no more memory than a planar copy
would, and no copy is paid for. A few inputs are copied first:

- An image whose voxels are all apart in memory (no axis steps one voxel:
  ``x[..., ::2]``, one channel of a channels-last image), sampled at enough
  points (:func:`copies`). In place, every tap of a stencil row fetches its own
  sector, against one or two in a contiguous image, and a copy costs a pass
  over the voxels: a point costs about as much as copying
  :data:`SPARSE_VOXELS_PER_STENCIL_ROW` voxels per row of its stencil.
- An image whose gradient is scattered, if its gradient can't share its strides
  (an expanded, cropped or stepped image): the gradient is written with the
  image's stencil, so it must have the image's layout, which ``empty_like``
  gives only a dense one.
- On CUDA before sm_90, a channels-last image that fills a third of L2 to all of
  it, in a backward that writes the image gradient but not the coordinates', at
  enough points (:func:`scatter_copy_bytes`).
- Samples whose ``(n, c)`` view needs a copy (:func:`samples_for`).
- The image (and weights) gradient an insertion's backward reads
  (:func:`contiguous`): its stencil is built for a contiguous image.

``benchmarks/bench_layouts.py`` times in place against copying first, on the
device at hand, for a stepped and a channels-last image.

A complex64 tensor is read as interleaved (re, im) float32 pairs, one voxel per
element: torch's strides count elements, so they are the kernels' voxel strides
as they are, for real and complex tensors alike (no ``view_as_real`` view: each
view is a torch dispatcher call, and the host path of a small launch is
dispatcher-bound).
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import torch

# A launch's layout: the values of `STRIDED`, `UNIT_X` and `DENSE` in
# `_mojo/_common.mojo`.
STRIDED = 0
UNIT_X = 1
DENSE = 2


class Strided(NamedTuple):
    """The voxel strides of a launch's inputs; None for an input that is contiguous.

    Read by field name on the Mojo side, and only in a launch that is not DENSE.
    """

    coords: tuple[int, ...] | None
    """``(n, ndim)`` coordinates."""
    image: tuple[int, ...] | None
    """The image as ``(c, s0, s1, s2)``: the spatial axes right-aligned, with
    extent-1 axes (stride 0) in front of them and in place of a missing channel
    axis."""
    samples: tuple[int, ...] | None
    """``(n, c)`` samples: the values inserted, or the gradient of the samples."""


#: The `Strided` of a launch whose inputs are all contiguous.
CONTIGUOUS = Strided(None, None, None)

#: A sparse image is copied from one point per this many voxels per row of the
#: stencil (``T ** (ndim - 1)`` rows for ``T`` taps per axis: 1 nearest, 2
#: bilinear, 4 bicubic or trilinear -- see :func:`copies`). On CUDA (RTX 6000
#: Ada; ``[::2, ::2]`` views of 4 x 2048^2 and 1 x 4096^2 images, a 256^3
#: ``[::2, ::2, ::2]`` view) in place and copying first broke even at about 6
#: voxels per point nearest (2D and 3D), 8-17 bilinear, 17-42 bicubic and 25
#: trilinear: 6, 4-9, 4-10 and 6 per row. A small image (128^3) favours in place
#: a little further, at a fraction of a millisecond either way.
SPARSE_VOXELS_PER_STENCIL_ROW = 6

_TAPS = (1, 2, 4)  # taps per axis, by interpolation code (nearest, linear, cubic)


def resolved(t: torch.Tensor) -> torch.Tensor:
    """``t`` with its lazy conjugate / negative bits applied (no copy if unset).

    A lazy conjugate / negative view (``x.conj()``, ``torch.imag(x.conj())``, the
    cotangent of a ``.conj()`` in a loss) shares its base's memory and carries a
    flag that a kernel reading the raw memory can't see. Unlike ``contiguous()``
    this keeps ``t``'s layout when there is nothing to resolve, and
    ``contiguous()`` would not resolve the bits anyway.
    """
    if t.is_conj():
        t = t.resolve_conj()
    if t.is_neg():
        t = t.resolve_neg()
    return t


def contiguous(t: torch.Tensor) -> torch.Tensor:
    """``t`` as contiguous memory holding its actual values (no copy if it does)."""
    return resolved(t).contiguous()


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


def _is_sparse(image: torch.Tensor) -> bool:
    """Whether no axis of ``image`` steps one voxel.

    Then no voxel has a neighbour next to it in memory.
    """
    for stride, extent in zip(image.stride(), image.shape, strict=True):
        if stride == 1 and extent > 1:
            return False
    return True


def _is_channels_last(image: torch.Tensor, ndim: int) -> bool:
    """Whether ``image``'s channels, more than one, are one voxel apart."""
    return image.dim() == ndim + 1 and image.shape[0] > 1 and image.stride(0) == 1


@functools.cache
def _cuda_scatter_copy_bytes(index: int) -> int:
    """:func:`scatter_copy_bytes` of CUDA device ``index``."""
    properties = torch.cuda.get_device_properties(index)
    if properties.major >= 9:
        return 0
    return getattr(properties, "L2_cache_size", 0)  # not in every torch version


def scatter_copy_bytes(device: torch.device) -> int:
    """The largest channels-last image copied to scatter its gradient alone.

    The L2 size on CUDA before sm_90, which adds a pixel's channels one float
    atomic at a time (sm_90+ has vector reductions: see "Channels-last pixels" in
    ``_mojo/_interp.mojo``); 0, never, elsewhere.

    On an RTX 6000 Ada (sm_89, 96 MB of L2; 4 and 16 channels), fwd+bwd in place
    took up to 2x as long as copying first between a third of L2 and all of it, if
    the launch writes each voxel about once or more (``n`` points times the taps of
    the stencil: bicubic up to 16 voxels per point, trilinear 8, bilinear 4).
    Smaller images and fewer points gain nothing, and the copy costs ~0.1 ms; on
    larger images in place is faster. With the coordinates' gradient too, in place
    is as fast or faster at every size.
    """
    return _cuda_scatter_copy_bytes(device.index) if device.type == "cuda" else 0


def copies(
    image: torch.Tensor,
    n: int,
    ndim: int,
    interp: int,
    *,
    grad_image: bool,
    grad_coords: bool,
) -> bool:
    """Whether a sample launch at ``n`` points reads a contiguous copy of ``image``.

    ``grad_image`` / ``grad_coords``: the launch writes the image gradient (which
    has the layout of the image it reads) / the coordinates' gradient; both False
    for a forward launch. ``interp`` is the launch's interpolation code.
    """
    if image.is_contiguous():
        return False
    if grad_image and not is_dense(tuple(image.shape), image.stride()):
        return True
    voxels = math.prod(image.shape[-ndim:])
    if grad_image and not grad_coords and _is_channels_last(image, ndim):
        size = image.numel() * image.element_size()
        most = scatter_copy_bytes(image.device)
        return most < 3 * size <= 3 * most and n * _TAPS[interp] ** ndim >= voxels
    if not _is_sparse(image):
        return False
    rows = _TAPS[interp] ** (ndim - 1)
    return n * rows * SPARSE_VOXELS_PER_STENCIL_ROW >= voxels


def image_for(
    image: torch.Tensor,
    n: int,
    ndim: int,
    interp: int,
    *,
    grad_image: bool,
    grad_coords: bool,
) -> torch.Tensor:
    """The image a sample launch reads: ``image``, or its copy (see :func:`copies`)."""
    if copies(image, n, ndim, interp, grad_image=grad_image, grad_coords=grad_coords):
        return image.contiguous()
    return image


def samples_for(samples: torch.Tensor, c: int) -> torch.Tensor:
    """``n * c`` samples of any shape as the ``(n, c)`` the kernels index.

    Contiguous samples are ``(n, c)`` in memory already. Others are reshaped: a
    view whenever the layout allows one (the gradient of a ``sum()`` is an
    expanded tensor: it is one), a copy otherwise -- which the caller must hand
    to the launch, to keep it alive.
    """
    samples = resolved(samples)
    if samples.is_contiguous() or (samples.dim() == 2 and samples.shape[1] == c):
        return samples
    return samples.reshape(-1, c)


def _image_strides(image: torch.Tensor, ndim: int) -> tuple[int, ...]:
    """``image``'s strides as those of the kernels' ``(c, s0, s1, s2)``."""
    strides = image.stride()
    if image.dim() == ndim:  # no channel axis
        return (0, *(0,) * (3 - ndim), *strides)
    return (strides[0], *(0,) * (3 - ndim), *strides[1:])


def layout_of(
    ndim: int,
    coords: torch.Tensor,
    image: torch.Tensor | None = None,
    samples: torch.Tensor | None = None,
) -> tuple[int, Strided]:
    """A launch's layout code and the strides of its inputs that aren't contiguous.

    ``image`` is the image a sample launch reads (an insertion's is always
    contiguous: leave it out), ``samples`` the ``(n, c)`` samples it reads
    (:func:`samples_for`). DENSE if every input given is contiguous; else
    UNIT_X if the image is contiguous or its x axis steps one voxel, STRIDED if
    not.
    """
    strided_coords = not coords.is_contiguous()
    strided_image = image is not None and not image.is_contiguous()
    strided_samples = samples is not None and not samples.is_contiguous()
    if not (strided_coords or strided_image or strided_samples):
        return DENSE, CONTIGUOUS
    layout = UNIT_X
    image_strides = None
    if strided_image:
        assert image is not None
        image_strides = _image_strides(image, ndim)
        if image_strides[-1] != 1 and image.shape[-1] != 1:
            layout = STRIDED
    return layout, Strided(
        coords.stride() if strided_coords else None,
        image_strides,
        samples.stride() if strided_samples else None,  # type: ignore[union-attr]
    )
