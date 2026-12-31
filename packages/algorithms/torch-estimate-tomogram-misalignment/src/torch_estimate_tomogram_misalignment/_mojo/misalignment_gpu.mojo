"""GPU entry points for the network's six convolution blocks, as a Python module.

    forward(session, n, addresses)
    backward(session, n, addresses)

for `n` patches of 96^3 voxels. The addresses, as made by
`teamtomo_mojo_utils.gpu.prepare_launch`, are those of

    forward:  x, partials, then per block  w, bias, gamma_beta, y, norm
    backward: seed gradient, gx, partials, then per block  wt, y, norm, g

(see `_blocks.mojo` for the buffers), then torch's stream (0 on Metal). The kernels
of a call run in order on one queue. On Metal the convolutions are those of
`_blocks_apple.mojo`.
"""

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext, DeviceStream, default_accelerator

from teamtomo_device_session import DeviceSession as _DeviceSession
from teamtomo_pointer import pointer_at

from _blocks import (
    F32Ptr,
    SPtr,
    ST,
    WPtr,
    WT,
    GROUPS,
    TILE,
    backward_first_kernel,
    backward_kernel,
    backward_norm_kernel,
    backward_seed_kernel,
    forward_first_kernel,
    forward_kernel,
    forward_norm_kernel,
    tiles_per_axis,
)
from _blocks_apple import (
    BACKWARD_NC,
    BACKWARD_NM,
    BACKWARD_T,
    FIRST_SIMDGROUPS,
    FIRST_TILE,
    FORWARD_NC,
    FORWARD_NM,
    FORWARD_TYX,
    FORWARD_TZ,
    LANES,
    backward_apple,
    backward_first_apple,
    forward_apple,
    forward_first_apple,
    tiles,
)

comptime DeviceSession = _DeviceSession["torch_estimate_tomogram_misalignment"]
comptime D = 96  # `model.PATCH_SIZE`
comptime RUN = 8  # voxels a thread computes along x, at full size
comptime BLOCKS = 6


def channels(level: Int) -> Int:
    """Channels of the output of a block; level 0 is the network's input."""
    return min(4 << level, 64) if level > 0 else 1


def size(level: Int) -> Int:
    """Voxels per axis of the output of a block."""
    return D >> max(level - 1, 0)


@always_inline
def _f32(address: PythonObject) raises -> F32Ptr:
    return pointer_at[Scalar[DType.float32]](Int(py=address))


@always_inline
def _s(address: PythonObject) raises -> SPtr:
    return pointer_at[Scalar[ST]](Int(py=address))


@always_inline
def _w(address: PythonObject) raises -> WPtr:
    return pointer_at[Scalar[WT]](Int(py=address))


struct Queue(Movable):
    """Where a call's kernels go: torch's CUDA stream, or the context's own queue.

    On torch's stream they are ordered with the surrounding torch operations. Metal
    has no such handoff, so there `finish` waits for the kernels instead.
    """

    var ctx: DeviceContext[]
    var stream: Optional[DeviceStream[]]

    def __init__(out self, session: PythonObject, stream: PythonObject) raises:
        var sess = session.downcast_value_ptr[DeviceSession]()
        var address = Int(py=stream)
        self.ctx = sess[].ctx
        self.stream = None
        if address != 0:
            sess[].ensure_stream(address)
            self.stream = sess[].stream

    def finish(self) raises:
        if not self.stream:
            self.ctx.synchronize()


def _forward_norm[
    level: Int, tiles: Int
](queue: Queue, n: Int, partials: F32Ptr, gb: F32Ptr, norm: F32Ptr) raises:
    comptime kernel = forward_norm_kernel[channels(level), size(level), tiles]
    var compiled = queue.ctx.compile_function[kernel]()
    if queue.stream:
        queue.stream.value().enqueue_function(
            compiled,
            partials,
            gb,
            norm,
            grid_dim=n,
            block_dim=GROUPS,
        )
    else:
        queue.ctx.enqueue_function(
            compiled,
            partials,
            gb,
            norm,
            grid_dim=n,
            block_dim=GROUPS,
        )


def _backward_norm[
    level: Int, tiles: Int
](queue: Queue, n: Int, partials: F32Ptr, norm: F32Ptr) raises:
    comptime kernel = backward_norm_kernel[channels(level), size(level), tiles]
    var compiled = queue.ctx.compile_function[kernel]()
    if queue.stream:
        queue.stream.value().enqueue_function(
            compiled,
            partials,
            norm,
            grid_dim=n,
            block_dim=GROUPS,
        )
    else:
        queue.ctx.enqueue_function(
            compiled,
            partials,
            norm,
            grid_dim=n,
            block_dim=GROUPS,
        )


def _forward_apple(queue: Queue, n: Int, a: PythonObject) raises:
    ref ctx = queue.ctx
    var partials = _f32(a[1])
    comptime e = tiles(D, FIRST_TILE)
    var first = ctx.compile_function[forward_first_apple[channels(1), D]]()
    ctx.enqueue_function(
        first,
        _f32(a[0]),
        _w(a[2]),
        _f32(a[3]),
        _s(a[5]),
        partials,
        grid_dim=(e, e, e * n),
        block_dim=FIRST_SIMDGROUPS * LANES,
    )
    _forward_norm[1, e * e * e](queue, n, partials, _f32(a[4]), _f32(a[6]))
    comptime for level in range(2, BLOCKS + 1):
        comptime CO = channels(level)
        comptime TZ = FORWARD_TZ[level]
        comptime T = FORWARD_TYX[level]
        comptime NM = FORWARD_NM[level]
        comptime NC = FORWARD_NC[level]
        comptime tz = tiles(size(level), TZ)
        comptime t = tiles(size(level), T)
        comptime kernel = forward_apple[
            channels(level - 1), CO, size(level - 1), TZ, T, NM, NC
        ]
        var at = 2 + 5 * (level - 1)
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            compiled,
            _s(a[at - 2]),
            _f32(a[at - 1]),
            _w(a[at]),
            _f32(a[at + 1]),
            _s(a[at + 3]),
            partials,
            grid_dim=(t, t, tz * n),
            block_dim=(TZ * T * T // (8 * NM)) * (CO // (8 * NC)) * LANES,
        )
        _forward_norm[level, tz * t * t](
            queue, n, partials, _f32(a[at + 2]), _f32(a[at + 4])
        )


def _forward_cuda(queue: Queue, n: Int, a: PythonObject) raises:
    ref stream = queue.stream.value()
    var partials = _f32(a[1])
    comptime tx = tiles_per_axis(D // RUN)
    comptime ty = tiles_per_axis(D)
    var compiled = queue.ctx.compile_function[
        forward_first_kernel[channels(1), D, RUN]
    ]()
    stream.enqueue_function(
        compiled,
        _f32(a[0]),
        _w(a[2]),
        _f32(a[3]),
        _s(a[5]),
        partials,
        grid_dim=(tx, ty, ty * n),
        block_dim=(TILE, TILE, TILE),
    )
    _forward_norm[1, tx * ty * ty](queue, n, partials, _f32(a[4]), _f32(a[6]))
    comptime for level in range(2, BLOCKS + 1):
        comptime CO = channels(level)
        comptime CH = min(CO, 16)
        comptime t = tiles_per_axis(size(level))
        var at = 2 + 5 * (level - 1)
        comptime kernel = forward_kernel[
            channels(level - 1), CO, size(level - 1), CH
        ]
        var compiled = queue.ctx.compile_function[kernel]()
        stream.enqueue_function(
            compiled,
            _s(a[at - 2]),
            _f32(a[at - 1]),
            _w(a[at]),
            _f32(a[at + 1]),
            _s(a[at + 3]),
            partials,
            grid_dim=(t * (CO // CH), t, t * n),
            block_dim=(TILE, TILE, TILE),
        )
        _forward_norm[level, t * t * t](
            queue, n, partials, _f32(a[at + 2]), _f32(a[at + 4])
        )


def forward(
    session: PythonObject,
    n_obj: PythonObject,
    a: PythonObject,
) raises -> PythonObject:
    var n = Int(py=n_obj)
    var queue = Queue(session, a[len(a) - 1])
    comptime if default_accelerator().is_apple_gpu():
        _forward_apple(queue, n, a)
    else:
        _forward_cuda(queue, n, a)
    queue.finish()
    return PythonObject(0)


def _backward_apple(queue: Queue, n: Int, a: PythonObject) raises:
    ref ctx = queue.ctx
    var partials = _f32(a[2])
    comptime for i in range(BLOCKS - 1):
        comptime level = BLOCKS - i  # from its output to that of level - 1
        comptime CI = channels(level - 1)
        comptime T = BACKWARD_T[level]
        comptime NM = BACKWARD_NM[level]
        comptime NC = BACKWARD_NC[level]
        comptime t = tiles(size(level), T)
        comptime kernel = backward_apple[
            CI, channels(level), size(level - 1), T, NM, NC
        ]
        var at = 3 + 4 * (level - 1)
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            compiled,
            _s(a[at + 3]),
            _s(a[at + 1]),
            _f32(a[at + 2]),
            _w(a[at]),
            _s(a[at - 3]),
            _f32(a[at - 2]),
            _s(a[at - 1]),
            partials,
            grid_dim=(t, t, t * n),
            block_dim=(T * T * T // (8 * NM)) * (CI // (8 * NC)) * LANES,
        )
        _backward_norm[level - 1, t * t * t](
            queue, n, partials, _f32(a[at - 2])
        )
    comptime e = tiles(D, FIRST_TILE)
    var first = ctx.compile_function[backward_first_apple[channels(1), D]]()
    ctx.enqueue_function(
        first,
        _s(a[6]),
        _s(a[4]),
        _f32(a[5]),
        _w(a[3]),
        _f32(a[1]),
        grid_dim=(e, e, e * n),
        block_dim=FIRST_SIMDGROUPS * LANES,
    )


def _backward_cuda(queue: Queue, n: Int, a: PythonObject) raises:
    ref stream = queue.stream.value()
    var partials = _f32(a[2])
    comptime for i in range(BLOCKS - 1):
        comptime level = BLOCKS - i  # from its output to that of level - 1
        comptime CI = channels(level - 1)
        comptime CH = 8
        comptime t = tiles_per_axis(size(level))
        var at = 3 + 4 * (level - 1)
        comptime kernel = backward_kernel[
            CI, channels(level), size(level - 1), CH
        ]
        var compiled = queue.ctx.compile_function[kernel]()
        stream.enqueue_function(
            compiled,
            _s(a[at + 3]),
            _s(a[at + 1]),
            _f32(a[at + 2]),
            _w(a[at]),
            _s(a[at - 3]),
            _f32(a[at - 2]),
            _s(a[at - 1]),
            partials,
            grid_dim=(t * (CI // CH), t, t * n),
            block_dim=(TILE, TILE, TILE),
        )
        _backward_norm[level - 1, t * t * t](
            queue, n, partials, _f32(a[at - 2])
        )
    comptime tx = tiles_per_axis(D // RUN)
    comptime ty = tiles_per_axis(D)
    var compiled_first = queue.ctx.compile_function[
        backward_first_kernel[channels(1), D, RUN]
    ]()
    stream.enqueue_function(
        compiled_first,
        _s(a[6]),
        _s(a[4]),
        _f32(a[5]),
        _w(a[3]),
        _f32(a[1]),
        grid_dim=(tx, ty, ty * n),
        block_dim=(TILE, TILE, TILE),
    )


def backward(
    session: PythonObject,
    n_obj: PythonObject,
    a: PythonObject,
) raises -> PythonObject:
    var n = Int(py=n_obj)
    var queue = Queue(session, a[len(a) - 1])
    var partials = _f32(a[2])
    comptime C = channels(BLOCKS)
    comptime CH = min(C, 16)
    comptime t = tiles_per_axis(size(BLOCKS))
    comptime last = 3 + 4 * (BLOCKS - 1)
    var compiled = queue.ctx.compile_function[
        backward_seed_kernel[C, size(BLOCKS), CH]
    ]()
    if queue.stream:
        queue.stream.value().enqueue_function(
            compiled,
            _f32(a[0]),
            _s(a[last + 1]),
            _f32(a[last + 2]),
            _s(a[last + 3]),
            partials,
            grid_dim=(t * (C // CH), t, t * n),
            block_dim=(TILE, TILE, TILE),
        )
    else:
        queue.ctx.enqueue_function(
            compiled,
            _f32(a[0]),
            _s(a[last + 1]),
            _f32(a[last + 2]),
            _s(a[last + 3]),
            partials,
            grid_dim=(t * (C // CH), t, t * n),
            block_dim=(TILE, TILE, TILE),
        )
    _backward_norm[BLOCKS, t * t * t](queue, n, partials, _f32(a[last + 2]))
    comptime if default_accelerator().is_apple_gpu():
        _backward_apple(queue, n, a)
    else:
        _backward_cuda(queue, n, a)
    queue.finish()
    return PythonObject(0)


@export
def PyInit_misalignment_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("misalignment_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[forward]("forward", docstring="Run the blocks.")
        m.def_function[backward](
            "backward", docstring="Gradient at the patches."
        )
        return m.finalize()
    except e:
        abort(String("failed to create misalignment_gpu: ", e))
