"""GPU entry point of the EER decoder (Python module `eer_gpu`).

The GPU runs the render pass only. The index pass -- parsing each frame from
its start to find the checkpoints, which is serial within a frame -- runs on
the CPU (`eer_cpu.index`, a few ms per hundred frames over all cores): on the
GPU, one thread per frame took 6-8x longer than the whole CPU decode. The
caller uploads the compressed frames and the checkpoints.

`_render_kernel` runs one thread per (frame, band): it restarts the frame's
decoder at the band's checkpoint and adds each event of the band into its
group's output image with an atomic add (the frames of a group run
concurrently). That is `n_frames * n_bands` short, independent threads, enough
to fill the GPU. The output, zeroed by the caller, is int32 or float32.

`render_gpu(session, bufs, params, addrs)`: `session` is this package's
`DeviceSession` for the tensors' device (teamtomo-mojo-utils'
`teamtomo_device_session.mojo`), `bufs` the device tensors (kept alive by the
caller), `params` the `EerParams` NamedTuple and `addrs` the raw device address
of each of `bufs` followed by torch's stream address (0 on Metal):
    data          uint8  the compressed frames, 4-byte aligned, padded
    frames        int64  [n_frames, 2] byte offset in `data`, byte count
    frame_group   int64  [n_frames] the group (output image) of each frame
    checkpoints   int32  [n_frames, n_bands + 1, 2] from `eer_cpu.index`
    out           int32 / float32 [n_groups, height * vsize, width * hsize]
On CUDA the kernel is enqueued on torch's current stream; on Metal on the
context's queue, and the call synchronises before returning.
"""

from max.gpu import global_idx
from std.math import ceildiv
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext, DeviceStream

from teamtomo_device_session import DeviceSession as _DeviceSession
from teamtomo_pointer import pointer_at

# this package's own specialisation: see teamtomo_device_session.mojo
comptime DeviceSession = _DeviceSession["eerfile"]

from eer_decode import (
    OUT_I32,
    BytePtr,
    EerParams,
    I64Ptr,
    U32Ptr,
    decode_band,
    read_params,
)

comptime BLOCK = 128


def _render_kernel[
    superres: Bool, dtype: DType
](
    data: BytePtr,
    frames: I64Ptr,
    frame_group: I64Ptr,
    cp: U32Ptr,
    out_ptr: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
    p: EerParams,
):
    var i = global_idx.x
    var n_bands = Int(p.n_bands)
    if i >= Int(p.n_frames) * n_bands:
        return
    # neighbouring threads: the same band of consecutive frames (of mostly the
    # same group), so their atomics land in the same small output region
    var n_frames = Int(p.n_frames)
    var k = i // n_frames
    var j = i - k * n_frames
    var g = Int(frame_group[unsafe_offset=j])
    var dst = out_ptr.unsafe_offset(g * p.plane())
    decode_band[superres, dtype, atomic=True](data, frames, j, k, p, cp, dst)


def _launch[
    superres: Bool, dtype: DType
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    data: BytePtr,
    frames: I64Ptr,
    frame_group: I64Ptr,
    cp: U32Ptr,
    out_addr: Int,
    p: EerParams,
) raises:
    var out_ptr = Pointer[Scalar[dtype], UntrackedOrigin[mut=True]](
        unsafe_from_address=out_addr
    )
    var n = Int(p.n_frames * p.n_bands)
    if n == 0:
        return
    var compiled = ctx.compile_function[_render_kernel[superres, dtype]]()
    if stream:
        stream.value().enqueue_function(
            compiled,
            data,
            frames,
            frame_group,
            cp,
            out_ptr,
            p.copy(),
            grid_dim=ceildiv(n, BLOCK),
            block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled,
            data,
            frames,
            frame_group,
            cp,
            out_ptr,
            p.copy(),
            grid_dim=ceildiv(n, BLOCK),
            block_dim=BLOCK,
        )


def _dispatch(
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    data: BytePtr,
    frames: I64Ptr,
    frame_group: I64Ptr,
    cp: U32Ptr,
    out_addr: Int,
    p: EerParams,
) raises:
    var i32 = Int(p.out_dtype) == OUT_I32
    if p.superres():
        if i32:
            _launch[True, DType.int32](
                ctx, stream, data, frames, frame_group, cp, out_addr, p
            )
        else:
            _launch[True, DType.float32](
                ctx, stream, data, frames, frame_group, cp, out_addr, p
            )
    elif i32:
        _launch[False, DType.int32](
            ctx, stream, data, frames, frame_group, cp, out_addr, p
        )
    else:
        _launch[False, DType.float32](
            ctx, stream, data, frames, frame_group, cp, out_addr, p
        )


def render_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs: PythonObject,
) raises -> PythonObject:
    """Render and group-sum indexed EER frames on the GPU (see module doc)."""
    var p = read_params(params_obj)
    if p.n_frames == 0:
        return PythonObject(0)
    var sess = session_obj.downcast_value_ptr[DeviceSession]()
    var ctx = sess[].ctx
    var data = pointer_at[UInt8](Int(py=addrs[0]))
    var frames = pointer_at[Int64](Int(py=addrs[1]))
    var frame_group = pointer_at[Int64](Int(py=addrs[2]))
    var cp = pointer_at[UInt32](Int(py=addrs[3]))
    var out_addr = Int(py=addrs[4])
    var sa = Int(py=addrs[5])
    if sa != 0:
        sess[].ensure_stream(sa)
        _dispatch(
            ctx, sess[].stream, data, frames, frame_group, cp, out_addr, p
        )
    else:
        _dispatch(ctx, None, data, frames, frame_group, cp, out_addr, p)
        ctx.synchronize()
    return PythonObject(0)


@export
def PyInit_eer_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("eer_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[render_gpu](
            "render_gpu",
            docstring="Render and group-sum indexed EER frames (GPU).",
        )
        return m.finalize()
    except e:
        abort(String("failed to create eer_gpu module: ", e))
