"""Cubic spline grids with torch-cubic-spline-grids' semantics, point by point.

Imported by a package's Mojo sources, which are built with this directory on
the include path (`mojo build -I`, see `teamtomo_mojo_utils.build`):

    from teamtomo_spline import BSPLINE, CATMULL_ROM, axis_weights, contract

Semantics are those of torch-cubic-spline-grids (`CubicBSplineGrid*d`,
`CubicCatmullRomGrid*d`):

- The grid data ARE the control points: there is no prefilter (no interpolating
  coefficient solve), so a uniform B-spline smooths its control points and a
  Catmull-Rom spline passes through them.
- Coordinates are normalised to [0, 1] and clamped there; an axis of `n`
  control points has its knots at `i / (n - 1)`. An axis of one control point
  is constant.
- Each axis is padded with one control point at each end by linear
  extrapolation, `p[-1] = 2 p[0] - p[1]` and `p[n] = 2 p[n - 1] - p[n - 2]`.
- At fractional position `t` in knot interval `[i, i + 1]` the value is
  `[1, t, t^2, t^3] @ M @ [p[i - 1], p[i], p[i + 1], p[i + 2]]`, with `M` the
  uniform cubic B-spline or the Catmull-Rom matrix (`_constants.py` there).

The padding is never materialised. It is linear and separable, so
`axis_weights` folds it into the 4 tap weights of each axis, and the taps index
the unpadded grid with their indices clamped into it; a point then costs one
tensor-product contraction over `4**ndim` control points (`contract`), and its
adjoint (`scatter`) is the gradient with respect to the control points.

Where many points share a knot interval, as do the pixels of an image row,
`fold_taps` and `interval_polynomial` turn the interval's 4 control points into
the coefficients of the cubic in `t` that the spline is there, so that each
point costs a Horner evaluation instead of a contraction. Their adjoints
(`interval_polynomial_adjoint`, then `fold_taps_adjoint`) take the gradient with
respect to those coefficients back to the 4 control points.

All arithmetic is float32. `F32Ptr` addresses raw (torch) memory, on the CPU or
a GPU.
"""

from std.atomic import Atomic, Ordering
from std.math import floor

# Raw pointer into a contiguous float32 buffer (a torch tensor, on CPU or GPU).
comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime W4 = SIMD[DType.float32, 4]
comptime I4 = SIMD[DType.int64, 4]

# Spline kinds: compile-time parameters of everything below.
comptime BSPLINE = 0
comptime CATMULL_ROM = 1


@always_inline
def basis_coefficients[kind: Int]() -> Array[W4, 4]:
    """Rows of `M`: the weights of the 4 taps are `sum_m t^m * rows[m]`.

    B-spline:    M = 1/6 [[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]]
    Catmull-Rom: M = 1/2 [[0, 2, 0, 0], [-1, 0, 1, 0], [2, -5, 4, -1], [-1, 3, -3, 1]]
    """
    comptime assert (
        kind == BSPLINE or kind == CATMULL_ROM
    ), "unknown spline kind"
    comptime if kind == BSPLINE:
        var m = Array[W4, 4](fill=W4(0))
        m[0] = W4(1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0)
        m[1] = W4(-0.5, 0.0, 0.5, 0.0)
        m[2] = W4(0.5, -1.0, 0.5, 0.0)
        m[3] = W4(-1.0 / 6.0, 0.5, -0.5, 1.0 / 6.0)
        return m^
    else:
        var m = Array[W4, 4](fill=W4(0))
        m[0] = W4(0.0, 1.0, 0.0, 0.0)
        m[1] = W4(-0.5, 0.0, 0.5, 0.0)
        m[2] = W4(1.0, -2.5, 2.0, -0.5)
        m[3] = W4(-0.5, 1.5, -1.5, 0.5)
        return m^


@always_inline
def basis[kind: Int](t: Float32) -> W4:
    """Weights of the taps `[p[i - 1], p[i], p[i + 1], p[i + 2]]` at `t` (Horner).
    """
    var m = basis_coefficients[kind]()
    return ((m[3] * t + m[2]) * t + m[1]) * t + m[0]


@always_inline
def basis_derivative[kind: Int](t: Float32) -> W4:
    """`d basis[kind](t) / dt`."""
    var m = basis_coefficients[kind]()
    return (m[3] * (3.0 * t) + m[2] * 2.0) * t + m[1]


@always_inline
def knot_interval(u: Float32, n: Int, mut i: Int, mut t: Float32):
    """Knot interval `i` in `[0, n - 2]` and position `t` in it of coordinate `u`.

    `u` is clamped to [0, 1]; `u == 1` falls at `t == 1` of the last interval.
    Needs `n >= 2`.
    """
    var x = min(max(u, 0.0), 1.0) * Float32(n - 1)
    i = min(Int(floor(x)), n - 2)
    t = x - Float32(i)


@always_inline
def axis_weights[
    kind: Int
](u: Float32, n: Int, stride: Int, mut w: W4, mut offsets: I4):
    """Tap weights, edge padding folded in, and tap offsets on one axis.

    Tap `k` reads the control point at `clamp(i - 1 + k, 0, n - 1)`, whose
    offset (`* stride`) is `offsets[k]`. A tap on the padding
    `p[-1] = 2 p[0] - p[1]` moves its weight onto `p[0]` (x2) and `p[1]` (x-1),
    which are taps 1 and 2 when `i == 0`; likewise at the far end. An axis of
    one control point puts all the weight on it.
    """
    if n == 1:
        w = W4(1.0, 0.0, 0.0, 0.0)
        offsets = I4(0)
        return
    var i = 0
    var t: Float32 = 0.0
    knot_interval(u, n, i, t)
    var b = basis[kind](t)
    w = b
    if i == 0:
        w[0] = 2.0 * b[0]
        w[2] = b[2] - b[0]
    if i == n - 2:
        w[3] = 2.0 * b[3]
        w[1] = b[1] - b[3]
    comptime for k in range(4):
        offsets[k] = Int64(min(max(i - 1 + k, 0), n - 1) * stride)


@always_inline
def contract[
    ndim: Int, a: Int = 0
](
    data: F32Ptr,
    base: Int,
    w: Array[W4, ndim],
    offsets: Array[I4, ndim],
) -> Float32:
    """`sum over taps of w[a][k_a] * ... * data[base + offsets[a][k_a] + ...]`.

    The tensor-product contraction over axes `a ..< ndim` (call with the
    default `a = 0`), with each axis' weights and offsets from `axis_weights`.
    """
    var acc: Float32 = 0.0
    comptime for k in range(4):
        var o = base + Int(offsets[a][k])
        comptime if a == ndim - 1:
            acc += w[a][k] * data[unsafe_offset=o]
        else:
            acc += w[a][k] * contract[ndim, a + 1](data, o, w, offsets)
    return acc


@always_inline
def scatter[
    ndim: Int, atomic: Bool, a: Int = 0
](
    data: F32Ptr,
    base: Int,
    v: Float32,
    w: Array[W4, ndim],
    offsets: Array[I4, ndim],
):
    """Adjoint of `contract`: `data[base + offset] += v * weight`, every tap.

    `atomic` makes each add a relaxed atomic, for points scattered concurrently
    into the same control points (GPU threads).
    """
    comptime for k in range(4):
        var o = base + Int(offsets[a][k])
        var vk = v * w[a][k]
        comptime if a == ndim - 1:
            comptime if atomic:
                _ = Atomic.fetch_add[ordering=Ordering.RELAXED](
                    data.unsafe_offset(o), vk
                )
            else:
                data[unsafe_offset=o] += vk
        else:
            scatter[ndim, atomic, a + 1](data, o, vk, w, offsets)


@always_inline
def fold_taps(v: W4, i: Int, n: Int) -> W4:
    """The padded control points `p[i - 1 .. i + 2]` of knot interval `i`.

    `v` holds the clamped taps `p[clamp(i - 1 + k, 0, n - 1)]`; at the ends the
    tap on the padding is replaced by its linear extrapolation. Needs `n >= 2`.
    """
    var p = v
    if i == 0:
        p[0] = 2.0 * v[1] - v[2]
    if i == n - 2:
        p[3] = 2.0 * v[2] - v[1]
    return p


@always_inline
def interval_polynomial[kind: Int](p: W4) -> W4:
    """Coefficients `c` of the spline on a knot interval: `c0 + c1 t + c2 t^2 + c3 t^3`.

    `p` are the interval's padded control points (`fold_taps`).
    """
    var m = basis_coefficients[kind]()
    return W4(
        (m[0] * p).reduce_add(),
        (m[1] * p).reduce_add(),
        (m[2] * p).reduce_add(),
        (m[3] * p).reduce_add(),
    )


@always_inline
def interval_polynomial_adjoint[kind: Int](g: W4) -> W4:
    """Adjoint of `interval_polynomial`: gradient of the padded control points.

    `g` is the gradient with respect to the coefficients `c`.
    """
    var m = basis_coefficients[kind]()
    return g[0] * m[0] + g[1] * m[1] + g[2] * m[2] + g[3] * m[3]


@always_inline
def fold_taps_adjoint(g: W4, i: Int, n: Int) -> W4:
    """Adjoint of `fold_taps`: gradient of the clamped taps `v` from that of `p`.

    Tap `k` of the result belongs to control point `clamp(i - 1 + k, 0, n - 1)`.
    """
    var v = g
    if i == 0:
        v[0] = 0.0
        v[1] += 2.0 * g[0]
        v[2] -= g[0]
    if i == n - 2:
        v[3] = 0.0
        v[2] += 2.0 * g[3]
        v[1] -= g[3]
    return v
