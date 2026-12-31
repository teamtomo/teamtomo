"""Non-differentiable kernel calls: lay out the inputs, pick CPU/GPU, launch.

The kernels read float32 memory in the layouts documented in
``_mojo/_common.mojo``::

    image   (c, *spatial) or (*spatial)   float32 or complex64
    coords  (n, ndim)                     float32
    samples n * c elements                image dtype (any shape)
    weights (*spatial,)                   float32

Every launch hands over the addresses of its buffers, and how its inputs lie as
:attr:`KernelParams.layout` and :attr:`KernelParams.strided`. Which inputs are
copied first, and how the rest are described, is decided in ``_layouts.py``.
Outputs are allocated here, contiguous; an image gradient has the layout of the
image its stencil is built for. Scalars cross the boundary once, as a
:class:`KernelParams` read by field name on the Mojo side.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any, NamedTuple

import torch

from ._gpu import device_index, prepare_launch
from ._kernels import cpu_kernels, device_session, gpu_kernels
from ._layouts import (
    Strided,
    contiguous,
    image_for,
    layout_of,
    samples_for,
)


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
    #: How the inputs lie: a layout code of ``_layouts`` (from ``layout_of``).
    layout: int
    #: The strides of the inputs that aren't contiguous (read unless ``DENSE``).
    strided: Strided


def _params(
    image: torch.Tensor,
    coords: torch.Tensor,
    ndim: int,
    interp: int,
    layout: tuple[int, Strided],
    *,
    has_weights: bool = False,
    need_grad_image: bool = False,
    need_grad_coords: bool = False,
    need_grad_values: bool = False,
    has_grad_weights: bool = False,
    zero_grad_image: bool = False,
) -> KernelParams:
    """Launch parameters for an ``image`` shaped ``(c, *spatial)`` or ``(*spatial)``.

    ``layout`` is the launch's layout code and strides (``_layouts.layout_of``).
    """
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
        *layout,
    )


def _launch(name: str, bufs: tuple[torch.Tensor, ...], params: KernelParams) -> None:
    """Run kernel ``name`` on ``bufs``.

    The callers guarantee that every buffer is contiguous or described in
    ``params.strided``, float32 or complex64, holds its actual values (see
    ``_layouts.resolved``), has the shape the ``params`` imply, and is on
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Image interpolated at coords, as an ``out_shape`` tensor of the image dtype.

    ``out_shape`` must hold ``n * c`` elements; the kernel fills it as a
    contiguous ``(n, c)`` block, so pass the caller's final ``(..., c)`` /
    ``(...)`` shape and no reshape is needed afterwards. Also returns the image
    the launch read: ``image`` or its copy (``_layouts.image_for``), which a
    backward pass that only gathers can read again.
    """
    image = image_for(
        image, coords.shape[0], ndim, interp, grad_image=False, grad_coords=False
    )
    params = _params(image, coords, ndim, interp, layout_of(ndim, coords, image))
    out = torch.empty(out_shape, dtype=image.dtype, device=image.device)
    _launch("sample_forward", (image, coords, out), params)
    return out, image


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
    # grad_image, as a zeroing kernel would race the scatter after it (Metal
    # tracks no hazards between Mojo launches: see "Metal hazards" in
    # `teamtomo_mojo_utils.gpu`). The launch's queue sync flushes the fill.
    # CPU: the partitioned kernel never visits samples outside the image, so
    # grad_coords must start at zero; a memset is cheap there.
    on_gpu = dev.type != "cpu"
    zero_in_kernel = dev.type == "cuda"
    image = image_for(
        image,
        coords.shape[0],
        ndim,
        interp,
        grad_image=need_grad_image,
        grad_coords=need_grad_coords,
    )
    c = image.shape[0] if image.dim() == ndim + 1 else 1
    grad_samples = samples_for(grad_samples, c)
    params = _params(
        image,
        coords,
        ndim,
        interp,
        layout_of(ndim, coords, image, grad_samples),
        need_grad_image=need_grad_image,
        need_grad_coords=need_grad_coords,
        zero_grad_image=zero_in_kernel,
    )
    # the image gradient has the image's layout: `empty_like` keeps the strides
    # of a dense one (any permutation, any storage offset), and `image_for` hands
    # over no other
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
        layout_of(ndim, coords, samples=values),
        has_weights=weights is not None,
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
        layout_of(ndim, coords, samples=values),
        need_grad_values=need_grad_values,
        need_grad_coords=need_grad_coords,
        has_grad_weights=grad_weights is not None,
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
    gw = contiguous(grad_weights) if grad_weights is not None else _dummy(dev)
    gi = contiguous(grad_image)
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
        dummy if sum else contiguous(grad),
        contiguous(grad) if sum else dummy,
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
