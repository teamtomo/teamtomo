"""GPU entry points of the Mojo image-interpolation kernels (Python module).

The CPU entry points are a separate extension module
(`image_interpolation_cpu.mojo`). The kernels themselves are in `_device.mojo`;
the per-sample math in `_interp.mojo` is shared with the CPU module.

Every entry point takes `(session, bufs, params, addrs)`: `session` is the
process-wide `DeviceSession` of the tensors' device (from teamtomo-mojo-utils'
`teamtomo_device_session.mojo`), `bufs` the tuple of torch device tensors (used
only for their identity here -- the kernels read/write their memory in place),
`params` a `KernelParams` NamedTuple read by field name, and `addrs` the raw
device address of each buffer in `bufs` order followed by torch's stream
address (0 on Metal). How the inputs lie is `params.layout` and
`params.strided` (see `_common.mojo`): each entry point turns its inputs into
the `TileTensor`s of that layout, then picks the `(ndim, interp)`
specialisation. Output buffers are allocated (and, where accumulated into,
zeroed) by the caller.

A non-zero stream address is torch's current CUDA stream: kernels are enqueued
on it, so they are ordered with the surrounding torch ops without any device
synchronisation. The `DeviceStream` wrapping it is created once and cached on
the session -- wrapping it per call issues a `cuStreamSynchronize` per launch
when the wrapper is torn down, which
serialises the host with the GPU and leaves the device idle between kernels.
A zero address (Metal) launches on the `DeviceContext` itself, with no
`DeviceStream` (MAX has none on Metal), and the entry point synchronises the
context before returning; the Python caller has flushed torch's MPS queue before
the launch (`teamtomo_mojo_utils.gpu.prepare_launch`, which calls
`pre_launch_sync`). Metal tracks no hazards between two Mojo launches on torch's
buffers, so on Metal an entry point launches one kernel per dependent chain (see
"Metal hazards between Mojo launches" in `teamtomo_mojo_utils.gpu`).
"""

from std.math import ceildiv
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext, DeviceStream

from teamtomo_device_session import DeviceSession as _DeviceSession
from teamtomo_spline import BSPLINE, CATMULL_ROM

# this package's own specialisation: see teamtomo_device_session.mojo
comptime DeviceSession = _DeviceSession["torch_image_interpolation"]

from _common import (
    BLOCK,
    CUBIC,
    DENSE,
    LINEAR,
    NEAREST,
    UNIT_X,
    F32Ptr,
    InterpParams,
    _dptr,
    _read_params,
    dense_coords,
    dense_image,
    dense_samples,
    strided_coords,
    strided_image,
    strided_samples,
    unit_x_image,
)
from _deform import DeformParams, deform_kernel, read_deform_params
from _deform_grad import deform_backward_kernel
from _device import (
    _launch_insert_backward,
    _launch_insert_forward,
    _launch_sample_backward,
    _launch_sample_forward,
)


# ---------------------------------------------------------------------------
# A launch's layout (see `_common.mojo`) -> its input tensors -> the kernel
# ---------------------------------------------------------------------------

# Only a STRIDED image can be channels-last: DENSE and UNIT_X fix the x stride
# at one voxel, so their sample kernels are built without the channels-last
# path (`runs=False`, see `_interp.mojo`), which would only cost them registers.
# (An image one pixel wide is UNIT_X whatever its strides; the planar path reads
# it correctly.)


def _sample_forward_as[
    ndim: Int, interp: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    img: F32Ptr,
    coords: F32Ptr,
    dst: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.layout == DENSE:
        _launch_sample_forward[ndim, interp, False](
            ctx, stream, dense_image(img, p), dense_coords[ndim](coords, p), dst, p
        )
    elif p.layout == UNIT_X:
        _launch_sample_forward[ndim, interp, False](
            ctx,
            stream,
            unit_x_image(img, strided, p),
            strided_coords(coords, strided, p),
            dst,
            p,
        )
    else:
        _launch_sample_forward[ndim, interp, True](
            ctx,
            stream,
            strided_image(img, strided, p),
            strided_coords(coords, strided, p),
            dst,
            p,
        )


def _sample_backward_as[
    ndim: Int, interp: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    img: F32Ptr,
    coords: F32Ptr,
    gout: F32Ptr,
    gimg: F32Ptr,
    gcoords: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.layout == DENSE:
        _launch_sample_backward[ndim, interp, False](
            ctx,
            stream,
            dense_image(img, p),
            dense_coords[ndim](coords, p),
            dense_samples(gout, p),
            gimg,
            gcoords,
            p,
        )
    elif p.layout == UNIT_X:
        _launch_sample_backward[ndim, interp, False](
            ctx,
            stream,
            unit_x_image(img, strided, p),
            strided_coords(coords, strided, p),
            strided_samples(gout, strided, p),
            gimg,
            gcoords,
            p,
        )
    else:
        _launch_sample_backward[ndim, interp, True](
            ctx,
            stream,
            strided_image(img, strided, p),
            strided_coords(coords, strided, p),
            strided_samples(gout, strided, p),
            gimg,
            gcoords,
            p,
        )


def _insert_forward_as[
    ndim: Int, interp: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    values: F32Ptr,
    coords: F32Ptr,
    img: F32Ptr,
    wimg: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.layout == DENSE:
        _launch_insert_forward[ndim, interp](
            ctx,
            stream,
            dense_samples(values, p),
            dense_coords[ndim](coords, p),
            dense_image(img, p),
            wimg,
            p,
        )
    else:
        _launch_insert_forward[ndim, interp](
            ctx,
            stream,
            strided_samples(values, strided, p),
            strided_coords(coords, strided, p),
            dense_image(img, p),
            wimg,
            p,
        )


def _insert_backward_as[
    ndim: Int, interp: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    values: F32Ptr,
    coords: F32Ptr,
    gimg: F32Ptr,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.layout == DENSE:
        _launch_insert_backward[ndim, interp](
            ctx,
            stream,
            dense_samples(values, p),
            dense_coords[ndim](coords, p),
            dense_image(gimg, p),
            gwimg,
            gvalues,
            gcoords,
            p,
        )
    else:
        _launch_insert_backward[ndim, interp](
            ctx,
            stream,
            strided_samples(values, strided, p),
            strided_coords(coords, strided, p),
            dense_image(gimg, p),
            gwimg,
            gvalues,
            gcoords,
            p,
        )


# ---------------------------------------------------------------------------
# (ndim, interp) -> kernel specialisation
# ---------------------------------------------------------------------------


def _dispatch_sample_forward(
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    img: F32Ptr,
    coords: F32Ptr,
    dst: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.ndim == 3:
        if p.interp == NEAREST:
            _sample_forward_as[3, NEAREST](ctx, stream, img, coords, dst, strided, p)
        elif p.interp == LINEAR:
            _sample_forward_as[3, LINEAR](ctx, stream, img, coords, dst, strided, p)
        else:
            _sample_forward_as[3, CUBIC](ctx, stream, img, coords, dst, strided, p)
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _sample_forward_as[2, NEAREST](ctx, stream, img, coords, dst, strided, p)
        elif p.interp == LINEAR:
            _sample_forward_as[2, LINEAR](ctx, stream, img, coords, dst, strided, p)
        else:
            _sample_forward_as[2, CUBIC](ctx, stream, img, coords, dst, strided, p)
    else:
        if p.interp == NEAREST:
            _sample_forward_as[1, NEAREST](ctx, stream, img, coords, dst, strided, p)
        elif p.interp == LINEAR:
            _sample_forward_as[1, LINEAR](ctx, stream, img, coords, dst, strided, p)
        else:
            _sample_forward_as[1, CUBIC](ctx, stream, img, coords, dst, strided, p)


def _dispatch_sample_backward(
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    img: F32Ptr,
    coords: F32Ptr,
    gout: F32Ptr,
    gimg: F32Ptr,
    gcoords: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.ndim == 3:
        if p.interp == NEAREST:
            _sample_backward_as[3, NEAREST](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
        elif p.interp == LINEAR:
            _sample_backward_as[3, LINEAR](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
        else:
            _sample_backward_as[3, CUBIC](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _sample_backward_as[2, NEAREST](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
        elif p.interp == LINEAR:
            _sample_backward_as[2, LINEAR](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
        else:
            _sample_backward_as[2, CUBIC](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
    else:
        if p.interp == NEAREST:
            _sample_backward_as[1, NEAREST](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
        elif p.interp == LINEAR:
            _sample_backward_as[1, LINEAR](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )
        else:
            _sample_backward_as[1, CUBIC](
                ctx, stream, img, coords, gout, gimg, gcoords, strided, p
            )


def _dispatch_insert_forward(
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    values: F32Ptr,
    coords: F32Ptr,
    img: F32Ptr,
    wimg: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.ndim == 3:
        if p.interp == NEAREST:
            _insert_forward_as[3, NEAREST](
                ctx, stream, values, coords, img, wimg, strided, p
            )
        elif p.interp == LINEAR:
            _insert_forward_as[3, LINEAR](
                ctx, stream, values, coords, img, wimg, strided, p
            )
        else:
            _insert_forward_as[3, CUBIC](
                ctx, stream, values, coords, img, wimg, strided, p
            )
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _insert_forward_as[2, NEAREST](
                ctx, stream, values, coords, img, wimg, strided, p
            )
        elif p.interp == LINEAR:
            _insert_forward_as[2, LINEAR](
                ctx, stream, values, coords, img, wimg, strided, p
            )
        else:
            _insert_forward_as[2, CUBIC](
                ctx, stream, values, coords, img, wimg, strided, p
            )
    else:
        if p.interp == NEAREST:
            _insert_forward_as[1, NEAREST](
                ctx, stream, values, coords, img, wimg, strided, p
            )
        elif p.interp == LINEAR:
            _insert_forward_as[1, LINEAR](
                ctx, stream, values, coords, img, wimg, strided, p
            )
        else:
            _insert_forward_as[1, CUBIC](
                ctx, stream, values, coords, img, wimg, strided, p
            )


def _dispatch_insert_backward(
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    values: F32Ptr,
    coords: F32Ptr,
    gimg: F32Ptr,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    if p.ndim == 3:
        if p.interp == NEAREST:
            _insert_backward_as[3, NEAREST](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
        elif p.interp == LINEAR:
            _insert_backward_as[3, LINEAR](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
        else:
            _insert_backward_as[3, CUBIC](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _insert_backward_as[2, NEAREST](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
        elif p.interp == LINEAR:
            _insert_backward_as[2, LINEAR](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
        else:
            _insert_backward_as[2, CUBIC](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
    else:
        if p.interp == NEAREST:
            _insert_backward_as[1, NEAREST](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
        elif p.interp == LINEAR:
            _insert_backward_as[1, LINEAR](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
            )
        else:
            _insert_backward_as[1, CUBIC](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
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
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var img = _dptr(addrs_obj[0])
    var coords = _dptr(addrs_obj[1])
    var dst = _dptr(addrs_obj[2])
    var sa = Int(py=addrs_obj[3])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_sample_forward(ctx, sess[].stream, img, coords, dst, strided, p)
    else:
        _dispatch_sample_forward(ctx, None, img, coords, dst, strided, p)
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
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var img = _dptr(addrs_obj[0])
    var coords = _dptr(addrs_obj[1])
    var gout = _dptr(addrs_obj[2])
    var gimg = _dptr(addrs_obj[3])
    var gcoords = _dptr(addrs_obj[4])
    var sa = Int(py=addrs_obj[5])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_sample_backward(
            ctx, sess[].stream, img, coords, gout, gimg, gcoords, strided, p
        )
    else:
        _dispatch_sample_backward(
            ctx, None, img, coords, gout, gimg, gcoords, strided, p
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
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var values = _dptr(addrs_obj[0])
    var coords = _dptr(addrs_obj[1])
    var img = _dptr(addrs_obj[2])
    var wimg = _dptr(addrs_obj[3])
    var sa = Int(py=addrs_obj[4])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_insert_forward(
            ctx, sess[].stream, values, coords, img, wimg, strided, p
        )
    else:
        _dispatch_insert_forward(ctx, None, values, coords, img, wimg, strided, p)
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
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var values = _dptr(addrs_obj[0])
    var coords = _dptr(addrs_obj[1])
    var gimg = _dptr(addrs_obj[2])
    var gwimg = _dptr(addrs_obj[3])
    var gvalues = _dptr(addrs_obj[4])
    var gcoords = _dptr(addrs_obj[5])
    var sa = Int(py=addrs_obj[6])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_insert_backward(
            ctx,
            sess[].stream,
            values,
            coords,
            gimg,
            gwimg,
            gvalues,
            gcoords,
            strided,
            p,
        )
    else:
        _dispatch_insert_backward(
            ctx, None, values, coords, gimg, gwimg, gvalues, gcoords, strided, p
        )
        ctx.synchronize()
    return PythonObject(0)


# ---------------------------------------------------------------------------
# apply_deformation_field: bufs = (frames, shifts, out, acc)
# ---------------------------------------------------------------------------


def _launch_deform[
    kind: Int, interp: Int, write: Bool, sum: Bool
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    frames: F32Ptr,
    shifts: F32Ptr,
    dst: F32Ptr,
    acc: F32Ptr,
    p: DeformParams,
) raises:
    var compiled = ctx.compile_function[
        deform_kernel[kind, interp, write, sum]
    ]()
    # one row of blocks per frame row: a block's pixels share their y weights
    var grid = (ceildiv(Int(p.w), BLOCK), Int(p.h))
    if stream:
        stream.value().enqueue_function(
            compiled,
            frames,
            shifts,
            dst,
            acc,
            p,
            grid_dim=grid,
            block_dim=BLOCK,
        )
    else:  # Metal: the context's own queue
        ctx.enqueue_function(
            compiled,
            frames,
            shifts,
            dst,
            acc,
            p,
            grid_dim=grid,
            block_dim=BLOCK,
        )


def _dispatch_deform_output[
    kind: Int, interp: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    frames: F32Ptr,
    shifts: F32Ptr,
    dst: F32Ptr,
    acc: F32Ptr,
    p: DeformParams,
    write: Bool,
    sum: Bool,
) raises:
    if write and sum:
        _launch_deform[kind, interp, True, True](
            ctx, stream, frames, shifts, dst, acc, p
        )
    elif sum:
        _launch_deform[kind, interp, False, True](
            ctx, stream, frames, shifts, dst, acc, p
        )
    else:
        _launch_deform[kind, interp, True, False](
            ctx, stream, frames, shifts, dst, acc, p
        )


def _dispatch_deform(
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    frames: F32Ptr,
    shifts: F32Ptr,
    dst: F32Ptr,
    acc: F32Ptr,
    p: DeformParams,
    kind: Int,
    interp: Int,
    write: Bool,
    sum: Bool,
) raises:
    if kind == BSPLINE:
        if interp == LINEAR:
            _dispatch_deform_output[BSPLINE, LINEAR](
                ctx, stream, frames, shifts, dst, acc, p, write, sum
            )
        else:
            _dispatch_deform_output[BSPLINE, CUBIC](
                ctx, stream, frames, shifts, dst, acc, p, write, sum
            )
    else:
        if interp == LINEAR:
            _dispatch_deform_output[CATMULL_ROM, LINEAR](
                ctx, stream, frames, shifts, dst, acc, p, write, sum
            )
        else:
            _dispatch_deform_output[CATMULL_ROM, CUBIC](
                ctx, stream, frames, shifts, dst, acc, p, write, sum
            )


def apply_deformation_field_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """GPU `apply_deformation_field`; bufs = (frames, shifts, out, acc)."""
    var p = read_deform_params(params_obj)
    if p.t == 0 or p.h == 0 or p.w == 0:
        return PythonObject(0)
    var kind = Int(py=params_obj.spline)
    var interp = Int(py=params_obj.interp)
    var write = Int(py=params_obj.write) != 0
    var sum = Int(py=params_obj.sum) != 0
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var frames = _dptr(addrs_obj[0])
    var shifts = _dptr(addrs_obj[1])
    var dst = _dptr(addrs_obj[2])
    var acc = _dptr(addrs_obj[3])
    var sa = Int(py=addrs_obj[4])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch_deform(
            ctx,
            sess[].stream,
            frames,
            shifts,
            dst,
            acc,
            p,
            kind,
            interp,
            write,
            sum,
        )
    else:
        _dispatch_deform(
            ctx, None, frames, shifts, dst, acc, p, kind, interp, write, sum
        )
        ctx.synchronize()
    return PythonObject(0)


# ---------------------------------------------------------------------------
# apply_deformation_field_backward:
# bufs = (frames, shifts, grad_out, grad_acc, grad_frames, grad_rows)
# ---------------------------------------------------------------------------


def _launch_deform_backward[
    kind: Int, interp: Int, grad_frames: Bool, grad_shifts: Bool
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    frames: F32Ptr,
    shifts: F32Ptr,
    grad_out: F32Ptr,
    grad_acc: F32Ptr,
    dst: F32Ptr,
    grad_rows: F32Ptr,
    p: DeformParams,
) raises:
    var compiled = ctx.compile_function[
        deform_backward_kernel[kind, interp, grad_frames, grad_shifts]
    ]()
    var grid = (ceildiv(Int(p.w), BLOCK), Int(p.h))
    if stream:
        stream.value().enqueue_function(
            compiled,
            frames,
            shifts,
            grad_out,
            grad_acc,
            dst,
            grad_rows,
            p,
            grid_dim=grid,
            block_dim=BLOCK,
        )
    else:  # Metal: the context's own queue
        ctx.enqueue_function(
            compiled,
            frames,
            shifts,
            grad_out,
            grad_acc,
            dst,
            grad_rows,
            p,
            grid_dim=grid,
            block_dim=BLOCK,
        )


def _dispatch_deform_backward[
    kind: Int, interp: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    addrs: PythonObject,
    p: DeformParams,
    need_frames: Bool,
    need_shifts: Bool,
) raises:
    var frames = _dptr(addrs[0])
    var shifts = _dptr(addrs[1])
    var grad_out = _dptr(addrs[2])
    var grad_acc = _dptr(addrs[3])
    var dst = _dptr(addrs[4])
    var grad_rows = _dptr(addrs[5])
    if need_frames and need_shifts:
        _launch_deform_backward[kind, interp, True, True](
            ctx, stream, frames, shifts, grad_out, grad_acc, dst, grad_rows, p
        )
    elif need_frames:
        _launch_deform_backward[kind, interp, True, False](
            ctx, stream, frames, shifts, grad_out, grad_acc, dst, grad_rows, p
        )
    else:
        _launch_deform_backward[kind, interp, False, True](
            ctx, stream, frames, shifts, grad_out, grad_acc, dst, grad_rows, p
        )


def apply_deformation_field_backward_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """GPU `apply_deformation_field_backward`, same bufs; see `_deform_grad.mojo`.
    """
    var p = read_deform_params(params_obj)
    if p.t == 0 or p.h == 0 or p.w == 0:
        return PythonObject(0)
    var kind = Int(py=params_obj.spline)
    var interp = Int(py=params_obj.interp)
    var need_frames = Int(py=params_obj.need_grad_frames) != 0
    var need_shifts = Int(py=params_obj.need_grad_shifts) != 0
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var sa = Int(py=addrs_obj[6])
    var stream: Optional[DeviceStream[]] = None
    if sa != 0:
        sess[].ensure_stream(sa)
        stream = sess[].stream
    if kind == BSPLINE:
        if interp == LINEAR:
            _dispatch_deform_backward[BSPLINE, LINEAR](
                ctx, stream, addrs_obj, p, need_frames, need_shifts
            )
        else:
            _dispatch_deform_backward[BSPLINE, CUBIC](
                ctx, stream, addrs_obj, p, need_frames, need_shifts
            )
    else:
        if interp == LINEAR:
            _dispatch_deform_backward[CATMULL_ROM, LINEAR](
                ctx, stream, addrs_obj, p, need_frames, need_shifts
            )
        else:
            _dispatch_deform_backward[CATMULL_ROM, CUBIC](
                ctx, stream, addrs_obj, p, need_frames, need_shifts
            )
    if sa == 0:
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
        m.def_function[apply_deformation_field_gpu](
            "apply_deformation_field_gpu",
            docstring="Resample frames through spline shift fields (GPU).",
        )
        m.def_function[apply_deformation_field_backward_gpu](
            "apply_deformation_field_backward_gpu",
            docstring="Adjoint of apply_deformation_field (GPU).",
        )
        return m.finalize()
    except e:
        abort(String("failed to create image_interpolation_gpu module: ", e))
