"""Keys cubic convolution weights, with the coefficient `a` a comptime parameter.

    from teamtomo_cubic import keys_weight, keys_weight_derivative, keys_taps

The Keys (1981) kernel, support |s| < 2:

    W(s) = (a + 2)|s|^3 - (a + 3)|s|^2 + 1          |s| <= 1
    W(s) = a|s|^3 - 5a|s|^2 + 8a|s| - 4a            1 < |s| < 2
    W(s) = 0                                        otherwise

`a = -0.5` is Catmull-Rom (torch-fourier-slice, whose gridding correction is
derived for it); `a = -0.75` is what torch's `grid_sample(mode="bicubic")` uses
(torch-image-interpolation, which must match it).

Two forms of the same weights:

- `keys_weight[a](s)`: the kernel at offset `s` from a tap, branching on the
  piece `|s|` is on;
- `keys_taps[a](t)`: the weights of the 4 taps at offsets -1, 0, 1, 2 from
  `floor(x)`, `t = x - floor(x)`, branch-free: each tap stays on one piece of
  the kernel, a fixed cubic in `t` whose coefficients are `keys_coefficients`.

All arithmetic is float32.
"""

comptime W4 = SIMD[DType.float32, 4]


@always_inline
def keys_weight[a: Float32](s_in: Float32) -> Float32:
    """Keys cubic convolution weight at offset `s_in`, support |s| < 2."""
    var s = -s_in if s_in < 0 else s_in
    if s < 1.0:
        return ((a + 2.0) * s - (a + 3.0)) * s * s + 1.0
    if s < 2.0:
        return ((a * s - 5.0 * a) * s + 8.0 * a) * s - 4.0 * a
    return 0.0


@always_inline
def keys_weight_derivative[a: Float32](s_in: Float32) -> Float32:
    """`d keys_weight[a](s) / ds`."""
    var sign: Float32 = -1.0 if s_in < 0 else 1.0
    var s = -s_in if s_in < 0 else s_in
    if s < 1.0:
        return sign * (3.0 * (a + 2.0) * s * s - 2.0 * (a + 3.0) * s)
    if s < 2.0:
        return sign * (3.0 * a * s * s - 10.0 * a * s + 8.0 * a)
    return 0.0


# The weights of the taps at offsets -1, 0, 1, 2 as cubics in `t`:
# `KEYS_T0 + KEYS_T1[a] t + KEYS_T2[a] t^2 + KEYS_T3[a] t^3`.
comptime KEYS_T0 = W4(0.0, 1.0, 0.0, 0.0)
comptime KEYS_T1[a: Float32] = W4(a, 0.0, -a, 0.0)
comptime KEYS_T2[a: Float32] = W4(-2.0 * a, -(a + 3.0), 2.0 * a + 3.0, a)
comptime KEYS_T3[a: Float32] = W4(a, a + 2.0, -(a + 2.0), -a)


@always_inline
def keys_coefficients[a: Float32]() -> Array[W4, 4]:
    """Rows `m`: the weights of the taps at offsets -1, 0, 1, 2 are `sum_j t^j m[j]`.
    """
    var m = Array[W4, 4](fill=W4(0))
    m[0] = KEYS_T0
    m[1] = KEYS_T1[a]
    m[2] = KEYS_T2[a]
    m[3] = KEYS_T3[a]
    return m^


@always_inline
def keys_taps[
    a: Float32, w: Int
](t: SIMD[DType.float32, w]) -> Array[SIMD[DType.float32, w], 4]:
    """Weights of the taps at offsets -1, 0, 1, 2 from `floor(x)`, `w` lanes at once.

    `t = x - floor(x)`. The same values as `keys_weight[a](t + 1 - k)`.
    """
    comptime c1 = KEYS_T1[a]
    comptime c2 = KEYS_T2[a]
    comptime c3 = KEYS_T3[a]
    var out = Array[SIMD[DType.float32, w], 4](fill=SIMD[DType.float32, w](0))
    comptime for k in range(4):
        out[k] = ((c3[k] * t + c2[k]) * t + c1[k]) * t + KEYS_T0[k]
    return out^


@always_inline
def keys_taps_derivative[
    a: Float32, w: Int
](t: SIMD[DType.float32, w]) -> Array[SIMD[DType.float32, w], 4]:
    """`d keys_taps[a](t) / dt`."""
    comptime c1 = KEYS_T1[a]
    comptime c2 = KEYS_T2[a]
    comptime c3 = KEYS_T3[a]
    var out = Array[SIMD[DType.float32, w], 4](fill=SIMD[DType.float32, w](0))
    comptime for k in range(4):
        out[k] = (3.0 * c3[k] * t + 2.0 * c2[k]) * t + c1[k]
    return out^
