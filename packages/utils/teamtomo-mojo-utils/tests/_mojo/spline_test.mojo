from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from teamtomo_spline import (
    BSPLINE,
    CATMULL_ROM,
    F32Ptr,
    I4,
    W4,
    axis_weights,
    contract,
    fold_taps,
    fold_taps_adjoint,
    interval_polynomial,
    interval_polynomial_adjoint,
    knot_interval,
    scatter,
)


def _ptr(t: PythonObject) raises -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(py=t.data_ptr()))


def _points[
    ndim: Int, kind: Int, adjoint: Bool
](grid: F32Ptr, coords: F32Ptr, values: F32Ptr, n: Int, res: List[Int]):
    var size = 1
    for a in range(ndim):
        size *= res[a]
    for s in range(n):
        var w = Array[W4, ndim](fill=W4(0))
        var offsets = Array[I4, ndim](fill=I4(0))
        var stride = 1
        comptime for j in range(ndim):
            comptime a = ndim - 1 - j
            var wa = W4(0)
            var oa = I4(0)
            axis_weights[kind](
                coords[unsafe_offset=s * ndim + a], res[a], stride, wa, oa
            )
            w[a] = wa
            offsets[a] = oa
            stride *= res[a]
        comptime if adjoint:
            scatter[ndim, False](grid, 0, values[unsafe_offset=s], w, offsets)
        else:
            values[unsafe_offset=s] = contract[ndim](grid, 0, w, offsets)


def _run[adjoint: Bool](
    grid: F32Ptr, coords: F32Ptr, values: F32Ptr, n: Int, kind: Int, res: List[Int]
):
    var ndim = len(res)
    if kind == BSPLINE:
        if ndim == 1:
            _points[1, BSPLINE, adjoint](grid, coords, values, n, res)
        elif ndim == 2:
            _points[2, BSPLINE, adjoint](grid, coords, values, n, res)
        else:
            _points[3, BSPLINE, adjoint](grid, coords, values, n, res)
    else:
        if ndim == 1:
            _points[1, CATMULL_ROM, adjoint](grid, coords, values, n, res)
        elif ndim == 2:
            _points[2, CATMULL_ROM, adjoint](grid, coords, values, n, res)
        else:
            _points[3, CATMULL_ROM, adjoint](grid, coords, values, n, res)


def evaluate(
    grid: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var res = List[Int]()
    for d in grid.shape:
        res.append(Int(py=d))
    var n = Int(py=coords.shape[0])
    _run[False](_ptr(grid), _ptr(coords), _ptr(values), n, Int(py=kind), res)
    return PythonObject(0)


def scatter_into(
    grid: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var res = List[Int]()
    for d in grid.shape:
        res.append(Int(py=d))
    var n = Int(py=coords.shape[0])
    _run[True](_ptr(grid), _ptr(coords), _ptr(values), n, Int(py=kind), res)
    return PythonObject(0)


def evaluate_by_interval(
    points: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var p = _ptr(points)
    var u = _ptr(coords)
    var out = _ptr(values)
    var n = Int(py=points.shape[0])
    for s in range(Int(py=coords.shape[0])):
        var i = 0
        var t: Float32 = 0.0
        knot_interval(u[unsafe_offset=s], n, i, t)
        var v = W4(0)
        comptime for k in range(4):
            v[k] = p[unsafe_offset=min(max(i - 1 + k, 0), n - 1)]
        var c: W4
        if Int(py=kind) == BSPLINE:
            c = interval_polynomial[BSPLINE](fold_taps(v, i, n))
        else:
            c = interval_polynomial[CATMULL_ROM](fold_taps(v, i, n))
        out[unsafe_offset=s] = ((c[3] * t + c[2]) * t + c[1]) * t + c[0]
    return PythonObject(0)


def scatter_by_interval(
    points: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var p = _ptr(points)
    var u = _ptr(coords)
    var g = _ptr(values)
    var n = Int(py=points.shape[0])
    for s in range(Int(py=coords.shape[0])):
        var i = 0
        var t: Float32 = 0.0
        knot_interval(u[unsafe_offset=s], n, i, t)
        var c = g[unsafe_offset=s] * W4(1.0, t, t * t, t * t * t)
        var v: W4
        if Int(py=kind) == BSPLINE:
            v = fold_taps_adjoint(interval_polynomial_adjoint[BSPLINE](c), i, n)
        else:
            v = fold_taps_adjoint(interval_polynomial_adjoint[CATMULL_ROM](c), i, n)
        comptime for k in range(4):
            p[unsafe_offset=min(max(i - 1 + k, 0), n - 1)] += v[k]
    return PythonObject(0)


@export
def PyInit_spline_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("spline_test")
        m.def_function[evaluate]("evaluate")
        m.def_function[scatter_into]("scatter_into")
        m.def_function[evaluate_by_interval]("evaluate_by_interval")
        m.def_function[scatter_by_interval]("scatter_by_interval")
        return m.finalize()
    except e:
        abort(String("failed to create spline_test: ", e))
