"""GPU kernels (one thread per sample) and their launchers.

The per-sample math is `_interp.mojo`, shared with the CPU module unchanged.
`InterpParams` is not `DevicePassable` (`Int` has no fixed width), so each
launcher packs it into a `DeviceParams` and the kernel unpacks it on entry.
Kernels read and write torch device memory in place: the Python caller passes
raw device addresses (see `_mojo_backend/_gpu.py`), so nothing is staged.

Every launcher enqueues on the `DeviceStream` it is handed, if any: torch's own
CUDA stream (wrapped once per `DeviceSession`, see `image_interpolation_gpu.mojo`)
so ordering with the surrounding torch ops is the stream's job. On Metal it is
handed none (torch's MPS queue can't be wrapped as a `DeviceStream`) and
launches on the `DeviceContext` itself, whose queue keeps the launches of one
call in order; the entry point synchronises the context before returning.

The backward kernels are specialised at compile time on which gradients they
produce: the coordinate gradient needs `ndim` weight derivatives per tap and
roughly triples the register footprint, and a kernel's register allocation
covers every path in its body, so a runtime branch would cost occupancy in
both. The voxel width (1 real / 2 complex, `_interp.mojo`'s `W`) is NOT
specialised, deliberately: kernels built for a fixed `W` came out with the
same registers and occupancy but a lower L1 hit rate and ran slower on every
multi-tap gather: ptxas schedules the tap loads differently for the smaller
body. The uniform runtime
branch on `p.inner` is free, so the cores take it.

The kernels are also specialised on the layout of their inputs (`DENSE`,
`UNIT_X`, `STRIDED`: see `_common.mojo`). A `DENSE` kernel must not read a
stride from a descriptor: see the note there. An insertion's scatter is bound
by its atomics and ran no slower with strides, but its `DENSE` launch passes
bare pointers instead of three descriptors, which a small launch notices.
"""

from max.gpu import global_idx
from std.math import ceildiv

from max.gpu.host import DeviceContext, DeviceStream

from _common import (
    BLOCK,
    DENSE,
    Coords,
    DeviceParams,
    F32Ptr,
    Image,
    InterpParams,
    Samples,
    _bare,
)
from _interp import (
    _insert_backward_impl,
    _insert_one,
    _sample_backward_impl,
    _sample_one,
)


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _fill_zero_kernel(dst: F32Ptr, dp: DeviceParams):
    """dst[0 : dp.total] = 0 -- lets a scatter kernel start from an uninitialised
    buffer without a separate torch fill (and its queue round trip)."""
    var i = global_idx.x
    if i < Int(dp.total):
        dst[unsafe_offset=i] = 0.0


def _sample_forward_kernel[
    ndim: Int, interp: Int, layout: Int
](img: Image, coords: Coords, dst: F32Ptr, dp: DeviceParams):
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _sample_one[ndim, interp, layout=layout](img, coords, dst, s, p)


def _sample_forward_dense_kernel[
    ndim: Int, interp: Int
](img: F32Ptr, coords: F32Ptr, dst: F32Ptr, dp: DeviceParams):
    """`_sample_forward_kernel` for contiguous inputs, on bare pointers."""
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _sample_one[ndim, interp, layout=DENSE](
        _bare[5](img), _bare[2](coords), dst, s, p
    )


def _sample_backward_kernel[
    ndim: Int, interp: Int, grad_image: Bool, grad_coords: Bool, layout: Int
](
    img: Image,
    coords: Coords,
    gout: Samples,
    gimg: Image,
    gcoords: F32Ptr,
    dp: DeviceParams,
):
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _sample_backward_impl[
        ndim, interp, True, grad_image, grad_coords, layout=layout
    ](
        img, coords, gout, gimg, gcoords, s, p
    )


def _sample_backward_dense_kernel[
    ndim: Int, interp: Int, grad_image: Bool, grad_coords: Bool
](
    img: F32Ptr,
    coords: F32Ptr,
    gout: F32Ptr,
    gimg: F32Ptr,
    gcoords: F32Ptr,
    dp: DeviceParams,
):
    """`_sample_backward_kernel` for contiguous inputs, on bare pointers."""
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _sample_backward_impl[
        ndim, interp, True, grad_image, grad_coords, layout=DENSE
    ](
        _bare[5](img),
        _bare[2](coords),
        _bare[3](gout),
        _bare[5](gimg),
        gcoords,
        s,
        p,
    )


def _insert_forward_kernel[
    ndim: Int, interp: Int
](values: Samples, coords: Coords, img: Image, wimg: F32Ptr, dp: DeviceParams):
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _insert_one[ndim, interp](values, coords, img, wimg, s, p)


def _insert_forward_dense_kernel[
    ndim: Int, interp: Int
](values: F32Ptr, coords: F32Ptr, img: F32Ptr, wimg: F32Ptr, dp: DeviceParams):
    """`_insert_forward_kernel` for contiguous inputs, on bare pointers."""
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _insert_one[ndim, interp, layout=DENSE](
        _bare[3](values), _bare[2](coords), _bare[5](img), wimg, s, p
    )


def _insert_backward_kernel[
    ndim: Int, interp: Int, grad_values: Bool, grad_coords: Bool, layout: Int
](
    values: Samples,
    coords: Coords,
    gimg: Image,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    dp: DeviceParams,
):
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _insert_backward_impl[ndim, interp, grad_values, grad_coords, layout=layout](
        values, coords, gimg, gwimg, gvalues, gcoords, s, p
    )


def _insert_backward_dense_kernel[
    ndim: Int, interp: Int, grad_values: Bool, grad_coords: Bool
](
    values: F32Ptr,
    coords: F32Ptr,
    gimg: F32Ptr,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    dp: DeviceParams,
):
    """`_insert_backward_kernel` for contiguous inputs, on bare pointers."""
    var s = global_idx.x
    if s >= Int(dp.total):
        return
    var p = dp.to_params(ndim, interp)
    _insert_backward_impl[ndim, interp, grad_values, grad_coords, layout=DENSE](
        _bare[3](values),
        _bare[2](coords),
        _bare[5](gimg),
        gwimg,
        gvalues,
        gcoords,
        s,
        p,
    )


# ---------------------------------------------------------------------------
# Launchers: pick the specialisation from the runtime params, then enqueue
# ---------------------------------------------------------------------------


@always_inline
def _launch_fill_zero(
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    dst: F32Ptr,
    count: Int,
    p: InterpParams,
) raises:
    """Zero `count` floats at `dst`, ordered before later launches on `stream`.
    """
    var dp = p.to_device(count)
    var compiled = ctx.compile_function[_fill_zero_kernel]()
    if stream:
        stream.value().enqueue_function(
            compiled, dst, dp, grid_dim=ceildiv(count, BLOCK), block_dim=BLOCK
        )
    else:  # Metal: the context's own queue
        ctx.enqueue_function(
            compiled, dst, dp, grid_dim=ceildiv(count, BLOCK), block_dim=BLOCK
        )


@always_inline
def _launch_sample_forward[
    ndim: Int, interp: Int, layout: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    img: Image,
    coords: Coords,
    dst: F32Ptr,
    p: InterpParams,
) raises:
    var dp = p.to_device(p.n)
    comptime if layout == DENSE:
        var compiled = ctx.compile_function[
            _sample_forward_dense_kernel[ndim, interp]
        ]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                img.ptr,
                coords.ptr,
                dst,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                img.ptr,
                coords.ptr,
                dst,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )
    else:
        var compiled = ctx.compile_function[
            _sample_forward_kernel[ndim, interp, layout]
        ]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                img,
                coords,
                dst,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                img,
                coords,
                dst,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )


@always_inline
def _enqueue_sample_backward[
    ndim: Int, interp: Int, grad_image: Bool, grad_coords: Bool, layout: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    img: Image,
    coords: Coords,
    gout: Samples,
    gimg: Image,
    gcoords: F32Ptr,
    dp: DeviceParams,
) raises:
    comptime if layout == DENSE:
        var compiled = ctx.compile_function[
            _sample_backward_dense_kernel[ndim, interp, grad_image, grad_coords]
        ]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                img.ptr,
                coords.ptr,
                gout.ptr,
                gimg.ptr,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                img.ptr,
                coords.ptr,
                gout.ptr,
                gimg.ptr,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )
    else:
        var compiled = ctx.compile_function[
            _sample_backward_kernel[ndim, interp, grad_image, grad_coords, layout]
        ]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                img,
                coords,
                gout,
                gimg,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                img,
                coords,
                gout,
                gimg,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )


@always_inline
def _launch_sample_backward[
    ndim: Int, interp: Int, layout: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    img: Image,
    coords: Coords,
    gout: Samples,
    gimg: Image,
    gcoords: F32Ptr,
    p: InterpParams,
) raises:
    var dp = p.to_device(p.n)
    if p.need_grad_coords != 0:
        if p.need_grad_image != 0:
            _enqueue_sample_backward[ndim, interp, True, True, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, dp
            )
        else:
            _enqueue_sample_backward[ndim, interp, False, True, layout](
                ctx, stream, img, coords, gout, gimg, gcoords, dp
            )
    else:
        _enqueue_sample_backward[ndim, interp, True, False, layout](
            ctx, stream, img, coords, gout, gimg, gcoords, dp
        )


@always_inline
def _launch_insert_forward[
    ndim: Int, interp: Int, layout: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    values: Samples,
    coords: Coords,
    img: Image,
    wimg: F32Ptr,
    p: InterpParams,
) raises:
    var dp = p.to_device(p.n)
    comptime if layout == DENSE:
        var compiled = ctx.compile_function[_insert_forward_dense_kernel[ndim, interp]]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                values.ptr,
                coords.ptr,
                img.ptr,
                wimg,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                values.ptr,
                coords.ptr,
                img.ptr,
                wimg,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )
    else:
        var compiled = ctx.compile_function[_insert_forward_kernel[ndim, interp]]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                values,
                coords,
                img,
                wimg,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                values,
                coords,
                img,
                wimg,
                dp,
                grid_dim=ceildiv(p.n, BLOCK),
                block_dim=BLOCK,
            )


@always_inline
def _enqueue_insert_backward[
    ndim: Int, interp: Int, grad_values: Bool, grad_coords: Bool, layout: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    values: Samples,
    coords: Coords,
    gimg: Image,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    dp: DeviceParams,
) raises:
    comptime if layout == DENSE:
        var compiled = ctx.compile_function[
            _insert_backward_dense_kernel[ndim, interp, grad_values, grad_coords]
        ]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                values.ptr,
                coords.ptr,
                gimg.ptr,
                gwimg,
                gvalues,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                values.ptr,
                coords.ptr,
                gimg.ptr,
                gwimg,
                gvalues,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )
    else:
        var compiled = ctx.compile_function[
            _insert_backward_kernel[ndim, interp, grad_values, grad_coords, layout]
        ]()
        if stream:
            stream.value().enqueue_function(
                compiled,
                values,
                coords,
                gimg,
                gwimg,
                gvalues,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )
        else:  # Metal: the context's own queue
            ctx.enqueue_function(
                compiled,
                values,
                coords,
                gimg,
                gwimg,
                gvalues,
                gcoords,
                dp,
                grid_dim=ceildiv(Int(dp.total), BLOCK),
                block_dim=BLOCK,
            )


@always_inline
def _launch_insert_backward[
    ndim: Int, interp: Int, layout: Int
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    values: Samples,
    coords: Coords,
    gimg: Image,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    p: InterpParams,
) raises:
    var dp = p.to_device(p.n)
    if p.need_grad_coords != 0:
        if p.need_grad_values != 0:
            _enqueue_insert_backward[ndim, interp, True, True, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, dp
            )
        else:
            _enqueue_insert_backward[ndim, interp, False, True, layout](
                ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, dp
            )
    else:
        _enqueue_insert_backward[ndim, interp, True, False, layout](
            ctx, stream, values, coords, gimg, gwimg, gvalues, gcoords, dp
        )
