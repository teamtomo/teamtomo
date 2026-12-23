"""Non-differentiable kernel calls: describe the buffers, pick CPU/GPU, launch.

The kernels read float32 memory in the layouts documented in
``_mojo/_common.mojo``::

    image   (c, *spatial) or (*spatial)   float32 or complex64
    coords  (n, ndim)                     float32
    samples n * c elements                image dtype (any shape)
    weights (*spatial,)                   float32

Every launch hands over the addresses of its buffers. The kernels take a buffer to
be contiguous unless :attr:`KernelParams.strided` describes how it lies: the
inputs a kernel only reads -- the image it samples, the coordinates, the values it
inserts, the gradient of the samples -- may have any strides, so a transposed,
channels-last, cropped or expanded input reaches the kernel without a copy (a
sparse image is packed first, and on CUDA a channels-last one sampled bicubically:
see :func:`pack_sparse`, :func:`pack_for_bicubic`). When all of them are
contiguous nothing is described, and the launch costs the host what bare pointers
do. A complex64 tensor is read as its interleaved (re, im) float32 pairs, without a
``view_as_real`` view (each view is a torch dispatcher call, and the host path of a
small launch is dispatcher-bound). Outputs are allocated here, contiguous; an image
gradient has the layout of the image its stencil is built for. Scalars cross the
boundary once, as a :class:`KernelParams` read by field name on the Mojo side.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any, NamedTuple

import torch

from ._gpu import device_index, prepare_launch
from ._kernels import cpu_kernels, device_session, gpu_kernels
from ._strided import StridedArg, is_dense, resolved, strided_arg


class KernelParams(NamedTuple):
    """Scalar parameters of one kernel launch (read by NAME on the Mojo side)."""

    ndim: int
    interp: int
    n: int
    c: int
    inner: int
    d0: int
    d1: int
    d2: int
    has_weights: int
    need_grad_image: int
    need_grad_coords: int
    need_grad_values: int
    has_grad_weights: int
    zero_grad_image: int
    threads: int
    #: How the inputs lie, from :func:`_strided_inputs`: None if all are contiguous.
    strided: tuple[StridedArg | None, ...] | None = None


def _params(
    image: torch.Tensor,
    coords: torch.Tensor,
    ndim: int,
    interp: int,
    *,
    has_weights: bool = False,
    need_grad_image: bool = False,
    need_grad_coords: bool = False,
    need_grad_values: bool = False,
    has_grad_weights: bool = False,
    zero_grad_image: bool = False,
    strided: tuple[StridedArg | None, ...] | None = None,
) -> KernelParams:
    """Launch parameters for an ``image`` shaped ``(c, *spatial)`` or ``(*spatial)``."""
    shape = image.shape
    c = shape[0] if len(shape) == ndim + 1 else 1
    d0, d1, d2 = (*shape[len(shape) - ndim :], 1, 1)[:3]
    return KernelParams(
        ndim,
        interp,
        coords.shape[0],
        c,
        2 if image.is_complex() else 1,
        d0,
        d1,
        d2,
        int(has_weights),
        int(need_grad_image),
        int(need_grad_coords),
        int(need_grad_values),
        int(has_grad_weights),
        int(zero_grad_image),
        # the CPU kernels use at most torch's intra-op thread count, so that
        # torch.set_num_threads() governs them like any torch operator (the
        # GPU kernels ignore it)
        torch.get_num_threads(),
        strided,
    )


def materialized(t: torch.Tensor) -> torch.Tensor:
    """``t`` as contiguous memory holding its actual values (no copy if it does).

    A lazy conjugate / negative view (``x.conj()``, ``torch.imag(x.conj())``,
    the cotangent of a ``.conj()`` in a loss) shares its base's memory and
    carries a flag that every torch operator honours -- but a kernel reading
    the raw buffer sees the un-conjugated / un-negated base. ``contiguous()``
    alone does not help: it returns a contiguous view as it is, flag included.
    """
    if t.is_conj():
        t = t.resolve_conj()
    if t.is_neg():
        t = t.resolve_neg()
    return t.contiguous()


def _image_arg(image: torch.Tensor, ndim: int) -> StridedArg:
    """``image`` (``(c, *spatial)`` or ``(*spatial)``) as the kernels' 5-D ``Image``.

    ``(c, d0, d1, d2, inner)``: a missing channel axis in front and missing
    spatial axes behind the given ones, all of extent 1.
    """
    arg = strided_arg(image, rank=ndim + 2, inner_axis=True)
    if ndim == 3:
        return arg
    address, shape, strides, dtype, device = arg
    pad = _PADDING[ndim]
    return StridedArg(
        address,
        shape[:-1] + pad[0] + shape[-1:],
        strides[:-1] + pad[1] + strides[-1:],
        dtype,
        device,
    )


# the (extents, strides) of the spatial axes `_image_arg` adds behind `ndim`
_PADDING = {1: ((1, 1), (0, 0)), 2: ((1,), (0,))}


def _strided_inputs(
    ndim: int,
    coords: torch.Tensor,
    image: torch.Tensor | None = None,
    samples: torch.Tensor | None = None,
) -> tuple[StridedArg | None, ...] | None:
    """How a launch's ``(coords, image, samples)`` lie; None if all are contiguous.

    An entry is None for an input that is contiguous (or not given). ``samples``
    must be ``(n, c)`` unless contiguous: see :func:`_as_samples`.
    """
    strided_coords = not coords.is_contiguous()
    strided_image = image is not None and not image.is_contiguous()
    strided_samples = samples is not None and not samples.is_contiguous()
    if not (strided_coords or strided_image or strided_samples):
        return None
    return (
        strided_arg(coords) if strided_coords else None,
        _image_arg(image, ndim) if strided_image else None,
        strided_arg(samples, inner_axis=True) if strided_samples else None,
    )


def _as_samples(samples: torch.Tensor, c: int) -> torch.Tensor:
    """``n * c`` samples of any shape as the kernels index them.

    Contiguous samples are ``(n, c)`` in memory already. Others are reshaped: a
    view whenever the layout allows one (the gradient of a ``sum()`` is an expanded
    tensor: it is one), a copy otherwise -- which the caller must hand to the
    launch, to keep it alive.
    """
    samples = resolved(samples)
    if samples.is_contiguous() or (samples.dim() == 2 and samples.shape[1] == c):
        return samples
    return samples.reshape(-1, c)


def pack_sparse(image: torch.Tensor) -> torch.Tensor:
    """``image``, copied to contiguous memory if no axis of it steps one voxel.

    In such a view (``x[..., ::2]``, one channel of a channels-last image) no two
    voxels are adjacent in memory, so a gather fetches cache lines it only partly
    uses. In place was up to 3.1x slower on CUDA than copying first, and only
    faster with few points per voxel, where both are fast.

    A channels-last, transposed, cropped or expanded image has an axis that steps
    one voxel, whatever the stride of its innermost axis: it is sampled in place.
    """
    for stride, extent in zip(image.stride(), image.shape, strict=True):
        if stride == 1 and extent > 1:
            return image
    return image.contiguous()


#: Devices on which :func:`pack_for_bicubic` copies, and the most pixels per point
#: at which it does. On CUDA (RTX 6000 Ada, 4 x 2048^2 channels-last, 1M points)
#: gathering in place takes 1.20 ms, copying first 0.74 ms, 0.28 ms of it the copy:
#: the two break even at about 11 pixels per point. On Metal and CPU in place is
#: never clearly slower.
_PACK_BICUBIC_DEVICES = ("cuda",)
_PACK_BICUBIC_PIXELS_PER_POINT = 11


def pack_for_bicubic(
    image: torch.Tensor, n: int, ndim: int, interp: int
) -> torch.Tensor:
    """``image``, copied to contiguous memory if a bicubic gather gains from it.

    That is a 2D image in which no pixel has its neighbour along a spatial axis
    next to it in memory (channels-last), gathered at enough points on CUDA. Only
    for a launch that gathers: the image gradient is faster scattered in place.
    """
    if interp != 2 or ndim != 2 or image.device.type not in _PACK_BICUBIC_DEVICES:
        return image
    (d0, d1), strides = image.shape[-2:], image.stride()[-2:]
    if 1 in strides or n * _PACK_BICUBIC_PIXELS_PER_POINT < d0 * d1:
        return image
    return image.contiguous()


def _launch(name: str, bufs: tuple[torch.Tensor, ...], params: KernelParams) -> None:
    """Run kernel ``name`` on ``bufs``.

    The callers guarantee that every buffer is contiguous or described in
    ``params.strided``, float32 or complex64, holds its actual values (see
    :func:`materialized`), has the shape the ``params`` imply, and is on
    ``bufs[0]``'s device: the kernels only ever see raw addresses, so nothing
    is re-checked here.
    """
    device = bufs[0].device
    if device.type == "cpu":
        getattr(cpu_kernels(), name)(bufs, params)
    else:
        addrs = prepare_launch(device, bufs)
        session = device_session(device_index(device))
        getattr(gpu_kernels(), name + "_gpu")(session, bufs, params, addrs)


@functools.cache
def _dummy(device: torch.device) -> torch.Tensor:
    """Placeholder buffer for outputs a launch does not produce.

    Cached per device: the kernels never touch it (its flag is off), and
    allocating a fresh one would cost a zero-fill launch per backward call.
    """
    return torch.zeros(1, dtype=torch.float32, device=device)


def _check_deterministic(what: str) -> None:
    """Raise (or warn) like a torch op without a deterministic implementation.

    The GPU scatter kernels accumulate with atomic adds in thread order, so
    their low bits change from run to run. The dispatch (``_api``) keeps them
    off the Mojo path while ``torch.use_deterministic_algorithms`` is on; this
    covers the flag being switched on between a forward and its backward.
    """
    if not torch.are_deterministic_algorithms_enabled():
        return
    message = (
        f"the Mojo GPU kernel for {what} does not have a deterministic "
        "implementation, but you set 'torch.use_deterministic_algorithms(True)'. "
        "Run the forward pass under "
        "torch_image_interpolation.use_backend('reference'), or turn the flag off "
        "for this operation."
    )
    if torch.is_deterministic_algorithms_warn_only_enabled():
        warnings.warn(message, UserWarning, stacklevel=2)
    else:
        raise RuntimeError(message)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


def sample_forward(
    image: torch.Tensor,
    coords: torch.Tensor,
    ndim: int,
    interp: int,
    out_shape: tuple[int, ...],
) -> torch.Tensor:
    """Image interpolated at coords, as an ``out_shape`` tensor of the image dtype.

    ``out_shape`` must hold ``n * c`` elements; the kernel fills it as a
    contiguous ``(n, c)`` block, so pass the caller's final ``(..., c)`` /
    ``(...)`` shape and no reshape is needed afterwards.
    """
    if not image.is_contiguous():
        image = pack_for_bicubic(image, coords.shape[0], ndim, interp)
    strided = _strided_inputs(ndim, coords, image)
    params = _params(image, coords, ndim, interp, strided=strided)
    out = torch.empty(out_shape, dtype=image.dtype, device=image.device)
    _launch("sample_forward", (image, coords, out), params)
    return out


def sample_backward(
    image: torch.Tensor,
    coords: torch.Tensor,
    grad_samples: torch.Tensor,
    ndim: int,
    interp: int,
    *,
    need_grad_image: bool,
    need_grad_coords: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Adjoint of :func:`sample_forward`; returns ``(grad_image, grad_coords)``."""
    dev = image.device
    if need_grad_image and dev.type != "cpu":
        _check_deterministic("the image gradient of a sample")
    # CUDA: the kernel zeroes grad_image itself and every thread writes its own
    # grad_coords slot, so both buffers can start uninitialised -- a torch fill
    # would cost a queue round trip before the launch. MPS: torch zeroes
    # grad_image. Mojo can't declare torch's buffers to its Metal encoder, so
    # Metal tracks no hazard between the zeroing kernel and the scatter kernel
    # after it: they overlapped now and then, leaving stale memory in the
    # gradient. The fill is flushed by the queue sync every launch does anyway.
    # CPU: the partitioned kernel never visits samples outside the image, so
    # grad_coords must start at zero; a memset is cheap there.
    on_gpu = dev.type != "cpu"
    zero_in_kernel = dev.type == "cuda"
    # The image gradient is written with the image's stencil, so it must have
    # the image's layout: `empty_like` keeps the strides of a dense layout (any
    # permutation, any storage offset). An expanded or cropped image is not
    # dense -- its gradient can't share its strides -- and is copied here.
    if (
        need_grad_image
        and not image.is_contiguous()
        and not is_dense(tuple(image.shape), image.stride())
    ):
        image = image.contiguous()
    c = image.shape[0] if image.dim() == ndim + 1 else 1
    grad_samples = _as_samples(grad_samples, c)
    params = _params(
        image,
        coords,
        ndim,
        interp,
        need_grad_image=need_grad_image,
        need_grad_coords=need_grad_coords,
        zero_grad_image=zero_in_kernel,
        strided=_strided_inputs(ndim, coords, image, grad_samples),
    )
    alloc_like = torch.empty_like if zero_in_kernel else torch.zeros_like
    alloc = torch.empty_like if on_gpu else torch.zeros_like
    grad_image = alloc_like(image) if need_grad_image else _dummy(dev)
    grad_coords = (
        alloc(coords, memory_format=torch.contiguous_format)
        if need_grad_coords
        else _dummy(dev)
    )
    _launch(
        "sample_backward",
        (image, coords, grad_samples, grad_image, grad_coords),
        params,
    )
    return (
        grad_image if need_grad_image else None,
        grad_coords if need_grad_coords else None,
    )


# ---------------------------------------------------------------------------
# insertion
# ---------------------------------------------------------------------------


def insert_forward(
    values: torch.Tensor,
    coords: torch.Tensor,
    image: torch.Tensor,
    weights: torch.Tensor | None,
    ndim: int,
    interp: int,
) -> None:
    """Image += splat(values) and, if given, weights += splat(1) -- IN PLACE.

    ``values`` is ``(n, c)`` in the image dtype.
    """
    params = _params(
        image,
        coords,
        ndim,
        interp,
        has_weights=weights is not None,
        strided=_strided_inputs(ndim, coords, samples=values),
    )
    w = weights if weights is not None else _dummy(image.device)
    _launch("insert_forward", (values, coords, image, w), params)


def insert_backward(
    values: torch.Tensor,
    coords: torch.Tensor,
    grad_image: torch.Tensor,
    grad_weights: torch.Tensor | None,
    ndim: int,
    interp: int,
    *,
    need_grad_values: bool,
    need_grad_coords: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Adjoint of :func:`insert_forward`; returns ``(grad_values, grad_coords)``."""
    params = _params(
        grad_image,
        coords,
        ndim,
        interp,
        need_grad_values=need_grad_values,
        need_grad_coords=need_grad_coords,
        has_grad_weights=grad_weights is not None,
        strided=_strided_inputs(ndim, coords, samples=values),
    )
    dev = grad_image.device
    # contiguous outputs, whatever the layout of the values and coordinates
    grad_values = (
        torch.empty_like(values, memory_format=torch.contiguous_format)
        if need_grad_values
        else _dummy(dev)
    )
    grad_coords = (
        torch.empty_like(coords, memory_format=torch.contiguous_format)
        if need_grad_coords
        else _dummy(dev)
    )
    # the weights gradient is indexed with the image gradient's stencil, which
    # holds when both are contiguous (see `_insert_one` in `_interp.mojo`)
    gw = materialized(grad_weights) if grad_weights is not None else _dummy(dev)
    gi = materialized(grad_image)
    _launch(
        "insert_backward",
        (values, coords, gi, gw, grad_values, grad_coords),
        params,
    )
    return (
        grad_values if need_grad_values else None,
        grad_coords if need_grad_coords else None,
    )


def _no_channels(coords: torch.Tensor, spatial: tuple[int, ...]) -> tuple:
    """Zero-channel image / values placeholders: the kernels then only touch weights."""
    dev = coords.device
    image = torch.empty((0, *spatial), dtype=torch.float32, device=dev)
    values = torch.empty((coords.shape[0], 0), dtype=torch.float32, device=dev)
    return image, values


def insert_weights_forward(
    coords: torch.Tensor, weights: torch.Tensor, ndim: int, interp: int
) -> None:
    """Weights += splat(1) at coords -- IN PLACE (no image update)."""
    image, values = _no_channels(coords, tuple(weights.shape))
    insert_forward(values, coords, image, weights, ndim, interp)


def insert_weights_backward(
    coords: torch.Tensor, grad_weights: torch.Tensor, ndim: int, interp: int
) -> torch.Tensor:
    """d(loss)/d(coords) through the weights splat only."""
    image, values = _no_channels(coords, tuple(grad_weights.shape))
    _, grad_coords = insert_backward(
        values,
        coords,
        image,
        grad_weights,
        ndim,
        interp,
        need_grad_values=False,
        need_grad_coords=True,
    )
    assert grad_coords is not None
    return grad_coords


# ---------------------------------------------------------------------------
# deformation fields
# ---------------------------------------------------------------------------


class DeformParams(NamedTuple):
    """Scalar parameters of an ``apply_deformation_field`` launch (read by NAME)."""

    t: int
    h: int
    w: int
    nh: int
    nw: int
    threads: int
    spline: int
    interp: int
    write: int = 0
    sum: int = 0
    has_grad_out: int = 0
    has_grad_acc: int = 0
    need_grad_frames: int = 0
    need_grad_shifts: int = 0


def apply_deformation_field(
    frames: torch.Tensor,
    shifts: torch.Tensor,
    spline: int,
    interp: int,
    *,
    sum: bool,
) -> torch.Tensor:
    """Resampled ``(t, h, w)`` frames or their ``(h, w)`` sum, in one pass.

    ``frames`` is contiguous float32 ``(t, h, w)``, ``shifts`` contiguous
    float32 ``(t, 2, nh, nw)`` on the same device; see ``_mojo/_deform.mojo``.
    """
    t, h, w = frames.shape
    nh, nw = shifts.shape[-2:]
    dev = frames.device
    out = _dummy(dev) if sum else torch.empty_like(frames)
    acc = torch.empty((h, w), dtype=torch.float32, device=dev) if sum else _dummy(dev)
    params = DeformParams(
        t, h, w, nh, nw, torch.get_num_threads(), spline, interp, int(not sum), int(sum)
    )
    if t == 0 and sum:
        acc.zero_()
    _launch_deform("apply_deformation_field", (frames, shifts, out, acc), params)
    return acc if sum else out


def apply_deformation_field_backward(
    frames: torch.Tensor | None,
    shifts: torch.Tensor,
    grad: torch.Tensor,
    shape: tuple[int, int, int],
    weights_y: torch.Tensor,
    spline: int,
    interp: int,
    *,
    sum: bool,
    need_grad_frames: bool,
    need_grad_shifts: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Adjoint of :func:`apply_deformation_field`: ``(grad_frames, grad_shifts)``.

    ``shape`` is the frames' ``(t, h, w)``. ``grad`` is the gradient of the
    output: of the frames, or of their sum with ``sum``.
    ``frames`` is only read for the gradient of the shifts and may be None
    without it. ``weights_y`` are the ``(h, nh)`` spline weights of the control
    point rows at each pixel row: the kernel reduces each row's gradient to the
    control point columns (``_mojo/_deform_grad.mojo``), they reduce the rows.
    """
    t, h, w = shape
    nh, nw = shifts.shape[-2:]
    dev = shifts.device
    if dev.type != "cpu":
        _check_deterministic("the gradient of apply_deformation_field")
    dummy = _dummy(dev)
    grad_frames = torch.zeros(shape, device=dev) if need_grad_frames else dummy
    grad_rows = torch.zeros((t, 2, h, nw), device=dev) if need_grad_shifts else dummy
    params = DeformParams(
        t,
        h,
        w,
        nh,
        nw,
        torch.get_num_threads(),
        spline,
        interp,
        has_grad_out=int(not sum),
        has_grad_acc=int(sum),
        need_grad_frames=int(need_grad_frames),
        need_grad_shifts=int(need_grad_shifts),
    )
    bufs = (
        dummy if frames is None else frames,
        shifts,
        dummy if sum else materialized(grad),
        materialized(grad) if sum else dummy,
        grad_frames,
        grad_rows,
    )
    _launch_deform("apply_deformation_field_backward", bufs, params)
    grad_shifts = None
    if need_grad_shifts:
        grad_shifts = weights_y.T @ grad_rows  # (t, 2, nh, nw)
    return (grad_frames if need_grad_frames else None, grad_shifts)


def _launch_deform(
    name: str, bufs: tuple[torch.Tensor, ...], params: DeformParams
) -> None:
    device = bufs[1].device
    kernels: Any
    if device.type == "cpu":
        kernels = cpu_kernels()
        getattr(kernels, name)(bufs, params)
    else:
        # load (and on first use, build) the kernels before the launch prep:
        # a build in between would let Metal evict the heaps it made resident
        kernels = gpu_kernels()
        session = device_session(device_index(device))
        addrs = prepare_launch(device, bufs)
        getattr(kernels, name + "_gpu")(session, bufs, params, addrs)
