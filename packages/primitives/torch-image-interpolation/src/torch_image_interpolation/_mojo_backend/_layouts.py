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

A few inputs are copied first:

- An image whose voxels are all apart in memory (no axis steps one voxel:
  ``x[..., ::2]``, one channel of a channels-last image), sampled at enough
  points (:data:`SPARSE_PIXELS_PER_POINT`): a gather fetches cache lines it only
  partly uses, which at many points costs more than the copy. At few points the
  copy costs more: in place is faster, on CUDA, Metal and the CPU alike.
- On CUDA, a channels-last 2D image gathered bicubically
  (:data:`PACK_BICUBIC_DEVICES`): in a forward launch at enough points
  (:data:`PACK_BICUBIC_PIXELS_PER_POINT`); in a backward launch whenever it
  writes the image gradient but not the coordinates' (scattering the gradient
  in the channels-last layout is slower than copying; with the coordinates'
  gradient too, in place is faster).
- An image whose gradient is scattered, if its gradient can't share its strides
  (an expanded, cropped or stepped image): the gradient is written with the
  image's stencil, so it must have the image's layout, which ``empty_like``
  gives only a dense one.
- Samples whose ``(n, c)`` view needs a copy (:func:`samples_for`).
- The image (and weights) gradient an insertion's backward reads
  (:func:`contiguous`): its stencil is built for a contiguous image.

``benchmarks/bench_layouts.py`` times in place against copying first for the
copied layouts, on the device at hand; the thresholds come from its numbers.

A complex64 tensor is read as interleaved (re, im) float32 pairs, one voxel per
element: torch's strides count elements, so they are the kernels' voxel strides
as they are, for real and complex tensors alike (no ``view_as_real`` view: each
view is a torch dispatcher call, and the host path of a small launch is
dispatcher-bound).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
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

#: Devices on which a channels-last 2D image is copied before a bicubic gather,
#: and the most pixels per point at which a forward launch copies it. On CUDA
#: (RTX 6000 Ada, 4 x 2048^2 channels-last, `bench_layouts.py --backward`) in
#: place and copying first break even at about 450k points, 9.3 pixels per
#: point. On Metal and the CPU in place was faster at every size. A backward
#: launch writing only the image gradient copies at any number of points: at
#: 1M points fwd+bwd took 3.64 ms in place against 2.54 ms copied (7.44 against
#: 5.35 ms the other way round with the coordinates' gradient too). That was on
#: sm_89, which scatters one float atomic per channel; sm_90+ adds a pixel's
#: channels as one vector reduction (`_mojo/_interp.mojo`), unmeasured there.
PACK_BICUBIC_DEVICES = ("cuda",)
PACK_BICUBIC_PIXELS_PER_POINT = 9.3

#: The most pixels per point at which a sparse 2D image (see `copies`) is copied
#: before a gather, by interpolation code (nearest, linear, cubic). On CUDA
#: (RTX 6000 Ada, a 4 x 2048^2 `[:, 1::2, 1::2]` view) copying first wins below
#: about 8-17 pixels per point for bilinear and 17-42 for bicubic, the middles
#: of which these are; above them in place wins (bilinear at 100k points: 0.24
#: against 0.40 ms). Metal and the CPU (M4 Pro) agree: at 42 pixels per point
#: in place is 2-9x faster, at 4 copying is as fast or faster. Nearest takes
#: linear's, unmeasured. A sparse 3D image is always copied (unmeasured).
SPARSE_PIXELS_PER_POINT = (12.5, 12.5, 29.5)

_BICUBIC = 2  # the interpolation code of a 2D bicubic sample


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


def _is_channels_last_bicubic(image: torch.Tensor, ndim: int, interp: int) -> bool:
    """Whether a launch is a bicubic gather of a channels-last 2D image."""
    return (
        interp == _BICUBIC
        and ndim == 2
        and image.device.type in PACK_BICUBIC_DEVICES
        and 1 not in image.stride()[-2:]
    )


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

    ``grad_image`` / ``grad_coords``: the launch writes the image gradient
    (which has the layout of the image it reads) / the coordinates' gradient;
    both False for a forward launch. ``interp`` is the launch's interpolation
    code.
    """
    if image.is_contiguous():
        return False
    pixels = image.shape[-2] * image.shape[-1] if ndim == 2 else 0
    if grad_image:
        if not is_dense(tuple(image.shape), image.stride()):
            return True
        return not grad_coords and _is_channels_last_bicubic(image, ndim, interp)
    if _is_sparse(image):
        return ndim != 2 or n * SPARSE_PIXELS_PER_POINT[interp] >= pixels
    return (
        _is_channels_last_bicubic(image, ndim, interp)
        and n * PACK_BICUBIC_PIXELS_PER_POINT >= pixels
    )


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
