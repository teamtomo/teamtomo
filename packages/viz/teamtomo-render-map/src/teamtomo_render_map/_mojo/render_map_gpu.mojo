"""GPU entry points, as a Python module.

Every entry point takes `(session, sizes, addresses)`: the cached `DeviceSession` of
the tensors' device, the fields of `Sizes`, and the device address of each buffer
followed by torch's stream address (0 on Metal), as made by
`teamtomo_mojo_utils.gpu.prepare_launch`.
"""

from std.math import ceildiv
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext

from teamtomo_device_session import DeviceSession as _DeviceSession
from teamtomo_pointer import pointer_at

from _kernels import (
    BLOCK,
    F32Ptr,
    I32Ptr,
    Sizes,
    color_kernel,
    count_rows_kernel,
    depth_kernel,
    emit_rows_kernel,
    light_kernel,
)

comptime DeviceSession = _DeviceSession["teamtomo_render_map"]


def _f32(address: PythonObject) raises -> F32Ptr:
    return pointer_at[Scalar[DType.float32]](Int(py=address))


def _i32(address: PythonObject) raises -> I32Ptr:
    return pointer_at[Scalar[DType.int32]](Int(py=address))


def _sizes(sizes: PythonObject) raises -> Sizes:
    return Sizes(
        Int64(Int(py=sizes[0])),
        Int64(Int(py=sizes[1])),
        Int64(Int(py=sizes[2])),
        Int64(Int(py=sizes[3])),
        Float32(Float64(py=sizes[4])),
    )


def count_rows_gpu(
    session: PythonObject, sizes: PythonObject, a: PythonObject
) raises -> PythonObject:
    var p = _sizes(sizes)
    var blocks = ceildiv(Int(p.a * p.b), BLOCK)
    var sess = session.downcast_value_ptr[DeviceSession]()
    var ctx: DeviceContext[] = sess[].ctx
    var compiled = ctx.compile_function[count_rows_kernel]()
    var stream = Int(py=a[3])
    if stream != 0:
        sess[].ensure_stream(stream)
        sess[].stream.value().enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _i32(a[2]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _i32(a[2]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
        ctx.synchronize()
    return PythonObject(0)


def emit_rows_gpu(
    session: PythonObject, sizes: PythonObject, a: PythonObject
) raises -> PythonObject:
    var p = _sizes(sizes)
    var blocks = ceildiv(Int(p.a * p.b), BLOCK)
    var sess = session.downcast_value_ptr[DeviceSession]()
    var ctx: DeviceContext[] = sess[].ctx
    var compiled = ctx.compile_function[emit_rows_kernel]()
    var stream = Int(py=a[8])
    if stream != 0:
        sess[].ensure_stream(stream)
        sess[].stream.value().enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _i32(a[2]),
            _i32(a[3]),
            _i32(a[4]),
            _f32(a[5]),
            _f32(a[6]),
            _i32(a[7]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _i32(a[2]),
            _i32(a[3]),
            _i32(a[4]),
            _f32(a[5]),
            _f32(a[6]),
            _i32(a[7]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
        ctx.synchronize()
    return PythonObject(0)


def depth_gpu(
    session: PythonObject, sizes: PythonObject, a: PythonObject
) raises -> PythonObject:
    var p = _sizes(sizes)
    var blocks = ceildiv(Int(p.a * p.b), BLOCK)
    var sess = session.downcast_value_ptr[DeviceSession]()
    var ctx: DeviceContext[] = sess[].ctx
    var compiled = ctx.compile_function[depth_kernel]()
    var stream = Int(py=a[4])
    if stream != 0:
        sess[].ensure_stream(stream)
        sess[].stream.value().enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _f32(a[2]),
            _i32(a[3]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _f32(a[2]),
            _i32(a[3]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
        ctx.synchronize()
    return PythonObject(0)


def color_gpu(
    session: PythonObject, sizes: PythonObject, a: PythonObject
) raises -> PythonObject:
    var p = _sizes(sizes)
    var blocks = ceildiv(Int(p.a * p.b), BLOCK)
    var sess = session.downcast_value_ptr[DeviceSession]()
    var ctx: DeviceContext[] = sess[].ctx
    var compiled = ctx.compile_function[color_kernel]()
    var stream = Int(py=a[6])
    if stream != 0:
        sess[].ensure_stream(stream)
        sess[].stream.value().enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _f32(a[2]),
            _i32(a[3]),
            _f32(a[4]),
            _f32(a[5]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled,
            _f32(a[0]),
            _i32(a[1]),
            _f32(a[2]),
            _i32(a[3]),
            _f32(a[4]),
            _f32(a[5]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
        ctx.synchronize()
    return PythonObject(0)


def light_gpu(
    session: PythonObject, sizes: PythonObject, a: PythonObject
) raises -> PythonObject:
    var p = _sizes(sizes)
    var blocks = ceildiv(Int(p.b), BLOCK)
    var sess = session.downcast_value_ptr[DeviceSession]()
    var ctx: DeviceContext[] = sess[].ctx
    var compiled = ctx.compile_function[light_kernel]()
    var stream = Int(py=a[6])
    if stream != 0:
        sess[].ensure_stream(stream)
        sess[].stream.value().enqueue_function(
            compiled,
            _f32(a[0]),
            _f32(a[1]),
            _f32(a[2]),
            _f32(a[3]),
            _i32(a[4]),
            _f32(a[5]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled,
            _f32(a[0]),
            _f32(a[1]),
            _f32(a[2]),
            _f32(a[3]),
            _i32(a[4]),
            _f32(a[5]),
            p,
            grid_dim=blocks,
            block_dim=BLOCK,
        )
        ctx.synchronize()
    return PythonObject(0)


@export
def PyInit_render_map_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("render_map_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[count_rows_gpu]("count_rows_gpu", docstring="Count cut edges and triangles per row.")
        m.def_function[emit_rows_gpu]("emit_rows_gpu", docstring="Write vertices, normals and faces.")
        m.def_function[depth_gpu]("depth_gpu", docstring="Rasterise the nearest depth.")
        m.def_function[color_gpu]("color_gpu", docstring="Rasterise the nearest triangles' colours.")
        m.def_function[light_gpu]("light_gpu", docstring="Light reaching each vertex.")
        return m.finalize()
    except e:
        abort(String("failed to create render_map_gpu: ", e))
