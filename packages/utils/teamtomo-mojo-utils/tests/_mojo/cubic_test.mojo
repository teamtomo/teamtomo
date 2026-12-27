from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from teamtomo_cubic import (
    keys_taps,
    keys_taps_derivative,
    keys_weight,
    keys_weight_derivative,
)

comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]


def _ptr(t: PythonObject) raises -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(py=t.data_ptr()))


def weights(s: PythonObject, dst: PythonObject) raises -> PythonObject:
    # out: (4, n) -- weight and derivative, a = -0.5 then a = -0.75
    var x = _ptr(s)
    var o = _ptr(dst)
    var n = Int(py=s.shape[0])
    for i in range(n):
        var v = x[unsafe_offset=i]
        o[unsafe_offset=0 * n + i] = keys_weight[-0.5](v)
        o[unsafe_offset=1 * n + i] = keys_weight_derivative[-0.5](v)
        o[unsafe_offset=2 * n + i] = keys_weight[-0.75](v)
        o[unsafe_offset=3 * n + i] = keys_weight_derivative[-0.75](v)
    return PythonObject(0)


def taps(t: PythonObject, dst: PythonObject) raises -> PythonObject:
    # out: (n, 4, 4) -- taps and derivatives, a = -0.5 then a = -0.75
    var x = _ptr(t)
    var o = _ptr(dst)
    for i in range(Int(py=t.shape[0])):
        var v = SIMD[DType.float32, 1](x[unsafe_offset=i])
        var w_a = keys_taps[-0.5, 1](v)
        var dw_a = keys_taps_derivative[-0.5, 1](v)
        var w_b = keys_taps[-0.75, 1](v)
        var dw_b = keys_taps_derivative[-0.75, 1](v)
        comptime for k in range(4):
            o[unsafe_offset=i * 16 + 0 + k] = w_a[k][0]
            o[unsafe_offset=i * 16 + 4 + k] = dw_a[k][0]
            o[unsafe_offset=i * 16 + 8 + k] = w_b[k][0]
            o[unsafe_offset=i * 16 + 12 + k] = dw_b[k][0]
    return PythonObject(0)


@export
def PyInit_cubic_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("cubic_test")
        m.def_function[weights]("weights")
        m.def_function[taps]("taps")
        return m.finalize()
    except e:
        abort(String("failed to create cubic_test: ", e))
