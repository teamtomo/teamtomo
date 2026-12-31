from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu import global_idx
from max.gpu.host import DeviceContext

from teamtomo_device_session import DeviceSession as _DeviceSession
from teamtomo_pointer import pointer_at

comptime DeviceSession = _DeviceSession["copy_gpu"]
comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime BLOCK = 256


def copy_kernel(source: F32Ptr, target: F32Ptr):
    var i = global_idx.x
    target[unsafe_offset=i] = source[unsafe_offset=i]


def copy_blocks(
    session: PythonObject, blocks: PythonObject, a: PythonObject
) raises -> PythonObject:
    """Copy `blocks * BLOCK` floats on Metal."""
    var source = pointer_at[Scalar[DType.float32]](Int(py=a[0]))
    var target = pointer_at[Scalar[DType.float32]](Int(py=a[1]))
    var n_blocks = Int(py=blocks)
    var ctx: DeviceContext[] = session.downcast_value_ptr[DeviceSession]()[].ctx
    var compiled = ctx.compile_function[copy_kernel]()
    ctx.enqueue_function(
        compiled, source, target, grid_dim=n_blocks, block_dim=BLOCK
    )
    ctx.synchronize()
    return PythonObject(0)


@export
def PyInit_copy_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("copy_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[copy_blocks]("copy_blocks")
        return m.finalize()
    except e:
        abort(String("failed to create copy_gpu: ", e))
