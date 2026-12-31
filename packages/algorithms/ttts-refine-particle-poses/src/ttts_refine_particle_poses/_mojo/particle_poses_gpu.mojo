"""GPU entry points of the scoring kernels, as a Python module.

Every entry point takes `(session, sizes, addresses)`: the cached `DeviceSession` of
the tensors' device, the fields of `Params`, and the device address of each buffer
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
    Params,
    correlate_kernel,
    sum_tilts_kernel,
)

comptime DeviceSession = _DeviceSession["ttts_refine_particle_poses"]


def _pointer(address: PythonObject) raises -> F32Ptr:
    return pointer_at[Scalar[DType.float32]](Int(py=address))


def _params(sizes: PythonObject) raises -> Params:
    return Params(
        Int64(Int(py=sizes[0])),
        Int64(Int(py=sizes[1])),
        Int64(Int(py=sizes[2])),
        Int64(Int(py=sizes[3])),
        Int64(Int(py=sizes[4])),
        Int64(Int(py=sizes[5])),
    )


def correlate_gpu(
    session: PythonObject, sizes: PythonObject, a: PythonObject
) raises -> PythonObject:
    var p = _params(sizes)
    var count = Int(p.n * p.r * p.t * p.b * (p.b // 2 + 1))
    var sess = session.downcast_value_ptr[DeviceSession]()
    var ctx: DeviceContext[] = sess[].ctx
    var compiled = ctx.compile_function[correlate_kernel]()
    var stream = Int(py=a[7])
    if stream != 0:
        sess[].ensure_stream(stream)
        sess[].stream.value().enqueue_function(
            compiled, _pointer(a[0]), _pointer(a[1]), _pointer(a[2]),
            _pointer(a[3]), _pointer(a[4]), _pointer(a[5]), _pointer(a[6]), p,
            grid_dim=ceildiv(count, BLOCK), block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled, _pointer(a[0]), _pointer(a[1]), _pointer(a[2]),
            _pointer(a[3]), _pointer(a[4]), _pointer(a[5]), _pointer(a[6]), p,
            grid_dim=ceildiv(count, BLOCK), block_dim=BLOCK,
        )
        ctx.synchronize()
    return PythonObject(0)


def sum_tilts_gpu(
    session: PythonObject, sizes: PythonObject, a: PythonObject
) raises -> PythonObject:
    var p = _params(sizes)
    var count = Int(p.n * p.r * p.j)
    var sess = session.downcast_value_ptr[DeviceSession]()
    var ctx: DeviceContext[] = sess[].ctx
    var compiled = ctx.compile_function[sum_tilts_kernel]()
    var stream = Int(py=a[3])
    if stream != 0:
        sess[].ensure_stream(stream)
        sess[].stream.value().enqueue_function(
            compiled, _pointer(a[0]), _pointer(a[1]), _pointer(a[2]), p,
            grid_dim=ceildiv(count, BLOCK), block_dim=BLOCK,
        )
    else:
        ctx.enqueue_function(
            compiled, _pointer(a[0]), _pointer(a[1]), _pointer(a[2]), p,
            grid_dim=ceildiv(count, BLOCK), block_dim=BLOCK,
        )
        ctx.synchronize()
    return PythonObject(0)


@export
def PyInit_particle_poses_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("particle_poses_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[correlate_gpu](
            "correlate_gpu", docstring="Project, filter and correlate."
        )
        m.def_function[sum_tilts_gpu](
            "sum_tilts_gpu", docstring="Sum correlation maps over tilts."
        )
        return m.finalize()
    except e:
        abort(String("failed to create particle_poses_gpu: ", e))
