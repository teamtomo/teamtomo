"""GPU entry points of the Mojo image-interpolation kernels (Python module).

The CPU entry points are a separate extension module
(`image_interpolation_cpu.mojo`). The kernels themselves are in `_device.mojo`;
the per-sample math in `_interp.mojo` is shared with the CPU module.

Every entry point takes `(session, bufs, params, addrs)`: `session` is the
process-wide `DeviceSession` of the tensors' device (from teamtomo-mojo-utils'
`teamtomo_device_session.mojo`), `bufs` the tuple of torch device tensors (used
only for their identity here -- the kernels read/write their memory in place),
`params` a `KernelParams` NamedTuple, and `addrs` the arguments describing each
buffer in `bufs` order -- a `StridedTensor` description for the inputs a kernel
only reads (see `_common.mojo`), a raw device address for the rest -- followed
by torch's stream address (0 on Metal). Output buffers are allocated (and, where
accumulated into, zeroed) by the caller.

A non-zero stream address is torch's current CUDA stream: kernels are enqueued
on it, so they are ordered with the surrounding torch ops without any device
synchronisation. The `DeviceStream` wrapping it is created once and cached on
the session -- wrapping it per call issues a `cuStreamSynchronize` per launch
when the wrapper is torn down, which
serialises the host with the GPU and leaves the device idle between kernels.
A zero address (Metal) launches on the `DeviceContext` itself, with no
`DeviceStream` (MAX has none on Metal), and the entry point synchronises the
context before returning; the Python caller has flushed torch's MPS queue before
the launch (`teamtomo_mojo_utils.gpu.pre_launch_sync`).
"""

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext, DeviceStream

from teamtomo_device_session import DeviceSession as _DeviceSession

# this package's own specialisation: see teamtomo_device_session.mojo
comptime DeviceSession = _DeviceSession["torch_image_interpolation"]

from _common import (
    CUBIC,
    DENSE,
    LINEAR,
    NEAREST,
    STRIDED,
    UNIT_X,
    Coords,
    F32Ptr,
    Image,
    InterpParams,
    Samples,
    _image_layout,
    _ptr,
    _read_params,
)
from _device import (
    _launch_fill_zero,
    _launch_insert_backward,
    _launch_insert_forward,
    _launch_sample_backward,
    _launch_sample_forward,
)


# ---------------------------------------------------------------------------
# (ndim, interp) -> kernel specialisation
# ---------------------------------------------------------------------------


def _dispatch_sample_forward_as[layout: Int](
    ctx: DeviceContext,
    stream: Optional[DeviceStream],
    p: InterpParams,
    img: Image,
    coords: Coords,
    dst: F32Ptr,
) raises:
    if p.ndim == 3:
        if p.interp == NEAREST:
            _launch_sample_forward[3, NEAREST, layout](ctx, stream, img, coords, dst, p)
        elif p.interp == LINEAR:
            _launch_sample_forward[3, LINEAR, layout](ctx, stream, img, coords, dst, p)
        else:
            _launch_sample_forward[3, CUBIC, layout](ctx, stream, img, coords, dst, p)
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _launch_sample_forward[2, NEAREST, layout](ctx, stream, img, coords, dst, p)
        elif p.interp == LINEAR:
            _launch_sample_forward[2, LINEAR, layout](ctx, stream, img, coords, dst, p)
        else:
            _launch_sample_forward[2, CUBIC, layout](ctx, stream, img, coords, dst, p)
    else:
        if p.interp == NEAREST:
            _launch_sample_forward[1, NEAREST, layout](ctx, stream, img, coords, dst, p)
        elif p.interp == LINEAR:
            _launch_sample_forward[1, LINEAR, layout](ctx, stream, img, coords, dst, p)
        else:
            _launch_sample_forward[1, CUBIC, layout](ctx, stream, img, coords, dst, p)


def _dispatch_sample_backward_as[layout: Int](
    ctx: DeviceContext,
    stream: Optional[DeviceStream],
    p: InterpParams,
    img: Image,
    coords: Coords,
    gout: Samples,
    gimg: Image,
    gcoords: F32Ptr,
) raises:
    if p.need_grad_image != 0 and p.zero_grad_image != 0:
        _launch_fill_zero(
            ctx, stream, gimg.ptr, p.c * p.spatial_size() * p.inner, p
        )
    if p.ndim == 3:
        if p.interp == NEAREST:
            _launch_sample_backward[3, NEAREST, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
        elif p.interp == LINEAR:
            _launch_sample_backward[3, LINEAR, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
        else:
            _launch_sample_backward[3, CUBIC, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _launch_sample_backward[2, NEAREST, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
        elif p.interp == LINEAR:
            _launch_sample_backward[2, LINEAR, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
        else:
            _launch_sample_backward[2, CUBIC, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
    else:
        if p.interp == NEAREST:
            _launch_sample_backward[1, NEAREST, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
        elif p.interp == LINEAR:
            _launch_sample_backward[1, LINEAR, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )
        else:
            _launch_sample_backward[1, CUBIC, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, p
            )


def _dispatch_insert_forward(
    ctx: DeviceContext,
    stream: Optional[DeviceStream],
    p: InterpParams,
    values: Samples,
    coords: Coords,
    img: Image,
    wimg: F32Ptr,
) raises:
    if p.ndim == 3:
        if p.interp == NEAREST:
            _launch_insert_forward[3, NEAREST](
                ctx, stream, values, coords, img, wimg, p
            )
        elif p.interp == LINEAR:
            _launch_insert_forward[3, LINEAR](
                ctx, stream, values, coords, img, wimg, p
            )
        else:
            _launch_insert_forward[3, CUBIC](
                ctx, stream, values, coords, img, wimg, p
            )
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _launch_insert_forward[2, NEAREST](
                ctx, stream, values, coords, img, wimg, p
            )
        elif p.interp == LINEAR:
            _launch_insert_forward[2, LINEAR](
                ctx, stream, values, coords, img, wimg, p
            )
        else:
            _launch_insert_forward[2, CUBIC](
                ctx, stream, values, coords, img, wimg, p
            )
    else:
        if p.interp == NEAREST:
            _launch_insert_forward[1, NEAREST](
                ctx, stream, values, coords, img, wimg, p
            )
        elif p.interp == LINEAR:
            _launch_insert_forward[1, LINEAR](
                ctx, stream, values, coords, img, wimg, p
            )
        else:
            _launch_insert_forward[1, CUBIC](
                ctx, stream, values, coords, img, wimg, p
            )


def _dispatch_insert_backward_as[layout: Int](
    ctx: DeviceContext,
    stream: Optional[DeviceStream],
    p: InterpParams,
    values: Samples,
    coords: Coords,
    gimg: Image,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
) raises:
    if p.ndim == 3:
        if p.interp == NEAREST:
            _launch_insert_backward[3, NEAREST, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
        elif p.interp == LINEAR:
            _launch_insert_backward[3, LINEAR, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
        else:
            _launch_insert_backward[3, CUBIC, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _launch_insert_backward[2, NEAREST, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
        elif p.interp == LINEAR:
            _launch_insert_backward[2, LINEAR, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
        else:
            _launch_insert_backward[2, CUBIC, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
    else:
        if p.interp == NEAREST:
            _launch_insert_backward[1, NEAREST, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
        elif p.interp == LINEAR:
            _launch_insert_backward[1, LINEAR, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )
        else:
            _launch_insert_backward[1, CUBIC, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, p
            )


# The layout of a launch (see `_common.mojo`) -> kernel specialisation. A launch
# with an input that isn't contiguous leaves `DENSE` altogether, whichever it is.


def _dispatch_sample_forward(
    ctx: DeviceContext,
    stream: Optional[DeviceStream],
    p: InterpParams,
    img: Image,
    coords: Coords,
    dst: F32Ptr,
) raises:
    if img.is_contiguous() and coords.is_contiguous():
        _dispatch_sample_forward_as[DENSE](
            ctx, stream, p, img, coords, dst
        )
    elif _image_layout(img, p) == UNIT_X:
        _dispatch_sample_forward_as[UNIT_X](
            ctx, stream, p, img, coords, dst
        )
    else:
        _dispatch_sample_forward_as[STRIDED](
            ctx, stream, p, img, coords, dst
        )


def _dispatch_sample_backward(
    ctx: DeviceContext,
    stream: Optional[DeviceStream],
    p: InterpParams,
    img: Image,
    coords: Coords,
    gout: Samples,
    gimg: Image,
    gcoords: F32Ptr,
) raises:
    if img.is_contiguous() and coords.is_contiguous() and gout.is_contiguous():
        _dispatch_sample_backward_as[DENSE](
            ctx, stream, p, img, coords, gout, gimg, gcoords
        )
    elif _image_layout(img, p) == UNIT_X:
        _dispatch_sample_backward_as[UNIT_X](
            ctx, stream, p, img, coords, gout, gimg, gcoords
        )
    else:
        _dispatch_sample_backward_as[STRIDED](
            ctx, stream, p, img, coords, gout, gimg, gcoords
        )


def _dispatch_insert_backward(
    ctx: DeviceContext,
    stream: Optional[DeviceStream],
    p: InterpParams,
    values: Samples,
    coords: Coords,
    gimg: Image,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
) raises:
    if values.is_contiguous() and coords.is_contiguous():
        _dispatch_insert_backward_as[DENSE](
            ctx, stream, p, values, coords, gimg, gwimg, gvalues, gcoords
        )
    else:
        _dispatch_insert_backward_as[UNIT_X](
            ctx, stream, p, values, coords, gimg, gwimg, gvalues, gcoords
        )


# ---------------------------------------------------------------------------
# Python entry points
# ---------------------------------------------------------------------------


def sample_forward_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """GPU `sample_forward`; bufs = (image, coords, samples)."""
    var p = _read_params(params_obj)
    if p.n == 0:
        return PythonObject(0)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var img = Image.from_python(addrs_obj[0])
    var coords = Coords.from_python(addrs_obj[1])
    var dst = _ptr(addrs_obj[2])
    var sa = Int(py=addrs_obj[3])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_sample_forward(ctx, sess[].stream, p, img, coords, dst)
    else:
        _dispatch_sample_forward(ctx, None, p, img, coords, dst)
        ctx.synchronize()
    return PythonObject(0)


def sample_backward_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """GPU `sample_backward`; bufs = (image, coords, grad_samples, grad_image, grad_coords).
    """
    var p = _read_params(params_obj)
    if p.n == 0:
        return PythonObject(0)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var img = Image.from_python(addrs_obj[0])
    var coords = Coords.from_python(addrs_obj[1])
    var gout = Samples.from_python(addrs_obj[2])
    var gimg = Image.from_python(addrs_obj[3])
    var gcoords = _ptr(addrs_obj[4])
    var sa = Int(py=addrs_obj[5])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_sample_backward(
            ctx, sess[].stream, p, img, coords, gout, gimg, gcoords
        )
    else:
        _dispatch_sample_backward(
            ctx, None, p, img, coords, gout, gimg, gcoords
        )
        ctx.synchronize()
    return PythonObject(0)


def insert_forward_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """GPU `insert_forward`; bufs = (values, coords, image, weights)."""
    var p = _read_params(params_obj)
    if p.n == 0:
        return PythonObject(0)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var values = Samples.from_python(addrs_obj[0])
    var coords = Coords.from_python(addrs_obj[1])
    var img = Image.from_python(addrs_obj[2])
    var wimg = _ptr(addrs_obj[3])
    var sa = Int(py=addrs_obj[4])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_insert_forward(
            ctx, sess[].stream, p, values, coords, img, wimg
        )
    else:
        _dispatch_insert_forward(
            ctx, None, p, values, coords, img, wimg
        )
        ctx.synchronize()
    return PythonObject(0)


def insert_backward_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """GPU `insert_backward`.

    bufs = (values, coords, grad_image, grad_weights, grad_values, grad_coords).
    """
    var p = _read_params(params_obj)
    if p.n == 0:
        return PythonObject(0)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var values = Samples.from_python(addrs_obj[0])
    var coords = Coords.from_python(addrs_obj[1])
    var gimg = Image.from_python(addrs_obj[2])
    var gwimg = _ptr(addrs_obj[3])
    var gvalues = _ptr(addrs_obj[4])
    var gcoords = _ptr(addrs_obj[5])
    var sa = Int(py=addrs_obj[6])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_insert_backward(
            ctx,
            sess[].stream,
            p,
            values,
            coords,
            gimg,
            gwimg,
            gvalues,
            gcoords,
        )
    else:
        _dispatch_insert_backward(
            ctx, None, p, values, coords, gimg, gwimg, gvalues, gcoords
        )
        ctx.synchronize()
    return PythonObject(0)


@export
def PyInit_image_interpolation_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("image_interpolation_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[sample_forward_gpu](
            "sample_forward_gpu",
            docstring="Interpolate an image at coordinates (GPU).",
        )
        m.def_function[sample_backward_gpu](
            "sample_backward_gpu", docstring="Adjoint of sample_forward (GPU)."
        )
        m.def_function[insert_forward_gpu](
            "insert_forward_gpu", docstring="Splat values into an image (GPU)."
        )
        m.def_function[insert_backward_gpu](
            "insert_backward_gpu", docstring="Adjoint of insert_forward (GPU)."
        )
        return m.finalize()
    except e:
        abort(String("failed to create image_interpolation_gpu module: ", e))
