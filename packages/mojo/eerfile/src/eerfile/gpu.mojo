"""The render pass on the GPU.

The index pass -- parsing each frame from its start to find the checkpoints,
which is serial within a frame -- stays on the CPU (`cpu.index_all`, a few ms per
hundred frames over all cores): on the GPU, one thread per frame took 6-8x
longer than the whole CPU decode. The caller uploads the compressed frames and
the checkpoints.

`_render_kernel` runs one thread per (frame, band): it restarts the frame's
decoder at the band's checkpoint and adds each event of the band into its
group's output image with an atomic add (the frames of a group run
concurrently). That is `n_frames * n_bands` short, independent threads, enough
to fill the GPU.

The buffers are those of `cpu.mojo`, in the memory of the device (`data` 4-byte
aligned), but for `frame_group`, int64 [n_frames]: the group of each frame.
"""

from max.gpu import global_idx
from max.gpu.host import DeviceContext, DeviceStream
from std.math import ceildiv
from std.sys import has_accelerator

from .decode import BytePtr, DecodeParams, I64Ptr, U32Ptr, decode_band

comptime BLOCK = 128


def _render_kernel[
    superres: Bool, dtype: DType
](
    data: BytePtr,
    frames: I64Ptr,
    frame_group: I64Ptr,
    cp: U32Ptr,
    out_ptr: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
    p: DecodeParams,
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


def launch_render[
    superres: Bool, dtype: DType
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    data: BytePtr,
    frames: I64Ptr,
    frame_group: I64Ptr,
    cp: U32Ptr,
    out_ptr: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
    p: DecodeParams,
) raises:
    """Add the frames of every group into `out_ptr`, which the caller zeroed.

    On `stream`, or on the context's own queue if there is none. Raises if this was
    compiled on a machine without a GPU, for which the kernel can't be compiled.
    """
    comptime if not has_accelerator():
        raise Error("eerfile was compiled on a machine without a GPU")
    else:
        _launch_render[superres, dtype](
            ctx, stream, data, frames, frame_group, cp, out_ptr, p
        )


def _launch_render[
    superres: Bool, dtype: DType
](
    ctx: DeviceContext[],
    stream: Optional[DeviceStream[]],
    data: BytePtr,
    frames: I64Ptr,
    frame_group: I64Ptr,
    cp: U32Ptr,
    out_ptr: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
    p: DecodeParams,
) raises:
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
