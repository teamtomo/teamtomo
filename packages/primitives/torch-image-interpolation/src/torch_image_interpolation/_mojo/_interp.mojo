"""Per-sample interpolation cores, generic over rank and interpolation kind.

Each function handles ONE sample `s` and is shared verbatim by the CPU loops
and the GPU threads. `ndim` (1, 2, 3) and `interp` (NEAREST, LINEAR, CUBIC) are
compile-time parameters, and every loop over axes or stencil taps is a
`comptime for`: the tap loops are unrolled and the small per-sample arrays are
only ever indexed by compile-time constants, so they stay in registers. (A
runtime-indexed `Array` is lowered to per-thread *local* memory on the
GPU -- ~1 of every 32 bytes fetched per sector is used -- which roughly
doubles the time of the trilinear gather.)

The interpolation is separable: per axis a stencil of `T` taps (1, 2 or 4) with
weights `w[a][k]` and derivatives `dw[a][k]`; a sample touches the `T ** ndim`
product taps. Edge handling mirrors the torch path of this package:

- a sample whose coordinate lies outside `[0, D_a - 1]` on any axis reads /
  writes / receives gradient nothing (it is masked to zero). A NaN coordinate
  is outside too (see `_inside`);
- taps that fall outside the image are clamped to the edge voxel. For CUBIC
  this is `grid_sample`'s `padding_mode="border"` behaviour for its 4x4
  stencil. A LINEAR (or NEAREST) tap can only fall outside at the upper edge,
  where the coordinate is exactly `D_a - 1` and the tap's weight is exactly 0:
  clamping it onto its neighbour (which the torch path also does, via
  `padding_mode="border"` / `ceil == floor`) leaves values and gradients
  unchanged, and lets the tap loops run without a validity branch per tap.
"""

from std.math import floor

from _common import (
    CUBIC,
    DENSE,
    LINEAR,
    NEAREST,
    STRIDED,
    UNIT_X,
    Coords,
    F32Ptr,
    Image,
    InterpParams,
    Samples,
    _add,
    _cubic_kernel,
    _cubic_kernel_derivative,
)


@always_inline
def _taps[interp: Int]() -> Int:
    """Taps per axis for an interpolation kind."""
    comptime if interp == NEAREST:
        return 1
    comptime if interp == LINEAR:
        return 2
    return 4


@always_inline
def _ipow(base: Int, exp: Int) -> Int:
    var r = 1
    for _ in range(exp):
        r *= base
    return r


@always_inline
def _tap_index(i: Int, a: Int, T: Int, ndim: Int) -> Int:
    """Axis-`a` tap of product tap `i` (the innermost axis varies fastest)."""
    return (i // _ipow(T, ndim - 1 - a)) % T


@always_inline
def _round_half_even(x: Float32) -> Float32:
    """Round to nearest, ties to even -- `torch.round`'s convention.

    `std.math.round` rounds ties away from zero, which disagrees with the torch
    path of this package on every coordinate with an exact .5 fraction (they
    are common with grid-derived coordinates).
    """
    # From the fractional part, which is exact -- not `floor(x + 0.5)`: for odd
    # integers x >= 2**23 the sum x + 0.5 is not representable and itself
    # rounds (to even) up to x + 1, one voxel off.
    var f = floor(x)
    var frac = x - f
    if frac > 0.5:
        return f + 1.0
    if frac == 0.5:
        # a tie: up iff `f` is odd (f < 2**23 here, so f / 2 is exact)
        var half = f * 0.5
        if half != floor(half):
            return f + 1.0
    return f


@always_inline
def _inside(x: Float32, d: Int) -> Bool:
    """Whether coordinate `x` lies within `[0, d - 1]`, the extent of an axis.

    Written so that NaN is OUTSIDE: every comparison with NaN is false, so the
    negated form (`x < 0 or x > d - 1`) would let a NaN coordinate through to
    `Int(floor(x))`, whose result is garbage that the index math then wraps
    out of bounds. The torch path drops such samples as well (its `>=` / `<=`
    mask is false for them). +-inf fail the comparisons like any far-away value.
    """
    return x >= 0.0 and x <= Float32(d - 1)


@always_inline
def _base_index[interp: Int](x: Float32) -> Int:
    """Index of the first tap along an axis for coordinate `x` (may be < 0 for CUBIC).
    """
    comptime if interp == NEAREST:
        return Int(_round_half_even(x))
    elif interp == LINEAR:
        return Int(floor(x))
    else:
        return Int(floor(x)) - 1


@always_inline
def _axis_weights[
    interp: Int, a: Int
](
    x: Float32,
    mut w: Array[Float32, 12],
    mut dw: Array[Float32, 12],
):
    """Fill axis `a`'s tap weights and weight derivatives for coordinate `x`.

    Weights live at `w[a * 4 + k]` (only the first `_taps[interp]()` are used).
    """
    comptime if interp == NEAREST:
        w[a * 4] = 1.0
        dw[a * 4] = 0.0
    elif interp == LINEAR:
        var t = x - floor(x)
        w[a * 4] = 1.0 - t
        w[a * 4 + 1] = t
        dw[a * 4] = -1.0
        dw[a * 4 + 1] = 1.0
    else:
        var t = x - floor(x)
        # taps at offsets -1, 0, 1, 2 from floor(x): kernel argument t - (k - 1)
        comptime for k in range(4):
            var s = t - Float32(k - 1)
            w[a * 4 + k] = _cubic_kernel(s)
            dw[a * 4 + k] = _cubic_kernel_derivative(s)


struct Stencil[ndim: Int, interp: Int]:
    """The separable stencil of one sample, held per axis.

    For axis `a` and tap `k < T`: `off[a * 4 + k]` is the tap's spatial offset
    in voxels of the image it was built for -- the index, clamped into the
    image, times that image's stride along `a`, which may be any (see `Image`);
    a voxel is `inner` scalars, so callers scale it by `W` --, `w[a * 4 + k]`
    its weight and `dw[a * 4 + k]` the weight's derivative w.r.t. the
    coordinate. Callers
    enumerate the `NT = T ** ndim` product taps with `comptime for i in
    range(NT)` and combine the per-axis entries through `offset[i]()`,
    `weight[i]()` and `dweight[i, axis]()`, whose indices are all compile-time
    constants.
    """

    comptime T = _taps[Self.interp]()
    comptime NT = _ipow(Self.T, Self.ndim)

    var inside: Bool
    var off: Array[Int, 12]
    var w: Array[Float32, 12]
    var dw: Array[Float32, 12]

    @always_inline
    def __init__[
        layout: Int = STRIDED
    ](out self, coords: Coords, s: Int, img: Image, p: InterpParams):
        """The stencil of sample `s` in `img`.

        `layout`: what the caller guarantees of the strides of `img` and `coords`
        (see `_common.mojo`).
        """
        self.inside = True
        self.off = Array[Int, 12](uninitialized=True)
        self.w = Array[Float32, 12](uninitialized=True)
        self.dw = Array[Float32, 12](uninitialized=True)

        var dims = Array[Int, 3](uninitialized=True)
        var base = Array[Int, 3](uninitialized=True)
        comptime for a in range(Self.ndim):
            var d = p.dim(a)
            dims[a] = d
            var at: Int
            comptime if layout == DENSE:
                at = s * Self.ndim + a
            else:
                at = coords.offset(s, a)
            var x = coords.ptr[unsafe_offset=at]
            if not _inside(x, d):
                self.inside = False
                return
            base[a] = _base_index[Self.interp](x)
            _axis_weights[Self.interp, a](x, self.w, self.dw)

        # DENSE: row-major strides of the spatial axes, from the extents
        var dense = Array[Int, 3](uninitialized=True)
        comptime if layout == DENSE:
            dense[Self.ndim - 1] = 1
            comptime for j in range(1, Self.ndim):
                comptime a = Self.ndim - 1 - j
                dense[a] = dense[a + 1] * dims[a + 1]

        # per-axis tap offsets, clamped into the image (see the module
        # docstring) and scaled by the stride in voxels (the image's strides
        # are in scalars, `inner` of them per voxel), so a product tap's offset
        # is a plain sum of `ndim` of these
        var shift = p.inner - 1  # / inner, which is 1 or 2
        comptime for a in range(Self.ndim):
            var d = dims[a]
            var stride: Int
            comptime if layout == DENSE:
                stride = dense[a]
            elif layout == UNIT_X and a == Self.ndim - 1:
                stride = 1
            else:
                stride = img.stride(1 + a) >> shift
            comptime for k in range(Self.T):
                var idx = base[a] + k
                if idx < 0:
                    idx = 0
                elif idx >= d:
                    idx = d - 1
                self.off[a * 4 + k] = idx * stride

    @always_inline
    def offset[i: Int](self) -> Int:
        """Flat spatial offset of product tap `i`."""
        var flat = 0
        comptime for j in range(Self.ndim):
            comptime a = Self.ndim - 1 - j
            comptime k = _tap_index(i, a, Self.T, Self.ndim)
            flat += self.off[a * 4 + k]
        return flat

    @always_inline
    def weight[i: Int](self) -> Float32:
        """Weight of product tap `i` (product of its axis weights, innermost first).
        """
        var g: Float32 = 1.0
        comptime for j in range(Self.ndim):
            comptime a = Self.ndim - 1 - j
            comptime k = _tap_index(i, a, Self.T, Self.ndim)
            g *= self.w[a * 4 + k]
        return g

    @always_inline
    def dweight[i: Int, axis: Int](self) -> Float32:
        """d(weight of product tap `i`) / d(coordinate `axis`)."""
        var g: Float32 = 1.0
        comptime for b in range(Self.ndim):
            comptime k = _tap_index(i, b, Self.T, Self.ndim)
            comptime if b == axis:
                g *= self.dw[b * 4 + k]
            else:
                g *= self.w[b * 4 + k]
        return g


# ---------------------------------------------------------------------------
# Sampling (gather) and its backward
#
# `inner` (1 for a real image, 2 for complex) selects the vector width `W` of
# the per-voxel loads and stores: a complex voxel is one 8-byte access rather
# than two 4-byte ones -- half the memory instructions and L1 wavefronts of the
# gathers, which are latency-bound. The CPU driver leaves `W = 0` and each
# core branches once (uniformly) on the runtime `p.inner`; the GPU kernels are
# specialised on `W`, so a kernel never carries the registers of the other
# width's code path.
# ---------------------------------------------------------------------------


# Channel and sample offsets. With runtime strides they come from the descriptors;
# in a `DENSE` launch from the extents, counted in voxels: `_step[layout, W]()`
# is the scalars per unit (the voxel width `W`, or 1 for a stride in scalars).


@always_inline
def _step[layout: Int, W: Int]() -> Int:
    return W if layout == DENSE else 1


@always_inline
def _channel_stride[layout: Int](img: Image, p: InterpParams) -> Int:
    """From one channel of `img` to the next, in units of `_step`."""
    comptime if layout == DENSE:
        return p.spatial_size()
    else:
        return img.stride(0)


@always_inline
def _sample_start[layout: Int](samples: Samples, s: Int, o: Int) -> Int:
    """Scalar offset of sample `s`'s first channel; `o`: if they are contiguous."""
    comptime if layout == DENSE:
        return o
    else:
        return s * samples.stride(0)


@always_inline
def _sample_step[layout: Int](samples: Samples) -> Int:
    """From one channel of a sample to the next, in units of `_step`."""
    comptime if layout == DENSE:
        return 1
    else:
        return samples.stride(1)


@always_inline
def _gather[
    ndim: Int, interp: Int, W: Int
](img: F32Ptr, base: Int, st: Stencil[ndim, interp]) -> SIMD[DType.float32, W]:
    """Sum over the stencil of `img[base + offset : + W] * weight`."""
    var acc = SIMD[DType.float32, W](0)
    comptime for i in range(st.NT):
        acc += img.unsafe_load[width=W](
            offset=base + st.offset[i]() * W
        ) * SIMD[DType.float32, W](st.weight[i]())
    return acc


@always_inline
def _gather_channels[
    ndim: Int, interp: Int, W: Int, layout: Int
](
    img: F32Ptr,
    cstride: Int,
    dst: F32Ptr,
    o: Int,
    c: Int,
    st: Stencil[ndim, interp],
):
    for ch in range(c):
        dst.unsafe_store(
            offset=o + ch * W,
            val=_gather[ndim, interp, W](
                img, ch * cstride * _step[layout, W](), st
            ),
        )


@always_inline
def _sample_one[
    ndim: Int, interp: Int, W: Int = 0, layout: Int = STRIDED
](img: Image, coords: Coords, dst: F32Ptr, s: Int, p: InterpParams):
    """Write samples[s, :, :] = image interpolated at coordinates[s].

    `dst` is the contiguous `(n, c, inner)` output.

    `W` is the vector width of a voxel (`p.inner`), or 0 to branch on `p.inner`
    at runtime. `layout`: that of `img` and `coords` (see `_common.mojo`).
    """
    var ci = p.c * p.inner
    var o = s * ci
    var st = Stencil[ndim, interp].__init__[layout](coords, s, img, p)
    if not st.inside:
        for j in range(ci):
            dst[unsafe_offset=o + j] = 0.0
        return
    # the descriptor is unpacked into locals here, once per sample: the tap
    # loops below then work on plain pointers, which no store can alias
    var img_p = img.ptr
    var cs = _channel_stride[layout](img, p)
    comptime if W == 0:
        if p.inner == 2:
            _gather_channels[ndim, interp, 2, layout](img_p, cs, dst, o, p.c, st)
        else:
            _gather_channels[ndim, interp, 1, layout](img_p, cs, dst, o, p.c, st)
    else:
        _gather_channels[ndim, interp, W, layout](img_p, cs, dst, o, p.c, st)


@always_inline
def _sample_backward_one[
    ndim: Int, interp: Int, atomic: Bool = True, layout: Int = STRIDED
](
    img: Image,
    coords: Coords,
    grad_out: Samples,
    grad_img: Image,
    grad_coords: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """Adjoint of `_sample_one` for sample `s`.

    `grad_img` must have `img`'s layout (the stencil is built for `img`);
    `grad_coords` is the contiguous `(n, ndim)` output. `layout` as in
    `_sample_one`, `DENSE` covering `grad_out` too.

    Splats `grad_out[s]` into `grad_img` (if `need_grad_image`; atomically unless
    the caller guarantees disjoint writes, see `_add`) and writes
    `grad_coords[s]` = d(loss)/d(coordinates[s]) via the analytical spatial
    derivative of the interpolant (if `need_grad_coords`).
    """
    if p.need_grad_coords != 0:
        if p.need_grad_image != 0:
            _sample_backward_impl[ndim, interp, atomic, True, True, layout=layout](
                img, coords, grad_out, grad_img, grad_coords, s, p
            )
        else:
            _sample_backward_impl[
                ndim, interp, atomic, False, True, layout=layout
            ](
                img, coords, grad_out, grad_img, grad_coords, s, p
            )
    else:
        _sample_backward_impl[ndim, interp, atomic, True, False, layout=layout](
            img, coords, grad_out, grad_img, grad_coords, s, p
        )


@always_inline
def _sample_backward_taps[
    ndim: Int,
    interp: Int,
    atomic: Bool,
    grad_image_needed: Bool,
    grad_coords_needed: Bool,
    W: Int,
](
    img: F32Ptr,
    grad_out: F32Ptr,
    grad_img: F32Ptr,
    go: Int,
    base: Int,
    st: Stencil[ndim, interp],
    mut gc: Array[Float32, 3],
):
    """One channel of `_sample_backward_impl`: `grad_out[go : go + W]` against
    the stencil at `img[base + offset]`."""
    var g = grad_out.unsafe_load[width=W](offset=go)
    comptime for i in range(st.NT):
        var idx = base + st.offset[i]() * W
        comptime if grad_image_needed:
            var contrib = g * SIMD[DType.float32, W](st.weight[i]())
            comptime for k in range(W):
                _add[atomic](grad_img, idx + k, contrib[k])
        comptime if grad_coords_needed:
            var gv = (g * img.unsafe_load[width=W](offset=idx)).reduce_add()
            comptime for a in range(ndim):
                gc[a] += gv * st.dweight[i, a]()


@always_inline
def _sample_backward_channels[
    ndim: Int,
    interp: Int,
    atomic: Bool,
    grad_image_needed: Bool,
    grad_coords_needed: Bool,
    W: Int,
    layout: Int,
](
    img: F32Ptr,
    cstride: Int,
    grad_out: F32Ptr,
    go: Int,
    gstep: Int,
    grad_img: F32Ptr,
    c: Int,
    st: Stencil[ndim, interp],
    mut gc: Array[Float32, 3],
):
    for ch in range(c):
        _sample_backward_taps[
            ndim, interp, atomic, grad_image_needed, grad_coords_needed, W
        ](
            img,
            grad_out,
            grad_img,
            go + ch * gstep * _step[layout, W](),
            ch * cstride * _step[layout, W](),
            st,
            gc,
        )


@always_inline
def _sample_backward_impl[
    ndim: Int,
    interp: Int,
    atomic: Bool,
    grad_image_needed: Bool,
    grad_coords_needed: Bool,
    W: Int = 0,
    layout: Int = STRIDED,
](
    img: Image,
    coords: Coords,
    grad_out: Samples,
    grad_img: Image,
    grad_coords: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """`_sample_backward_one` with the `need_grad_*` flags fixed at compile time.

    The two gradients need very different register budgets (the coordinate
    gradient carries `ndim` weight derivatives per tap), so a GPU kernel
    specialised on the flags it actually needs runs at a higher occupancy
    than one holding both paths behind a runtime branch. `W` as in
    `_sample_one`, `layout` as in `_sample_backward_one`.
    """
    var o = s * p.c * p.inner
    var st = Stencil[ndim, interp].__init__[layout](coords, s, img, p)
    var gc = Array[Float32, 3](fill=0.0)
    if st.inside:
        # unpacked once per sample (see `_sample_one`)
        var img_p = img.ptr
        var cs = _channel_stride[layout](img, p)
        var gout_p = grad_out.ptr
        var go = _sample_start[layout](grad_out, s, o)
        var gstep = _sample_step[layout](grad_out)
        var gimg_p = grad_img.ptr
        comptime if W == 0:
            if p.inner == 2:
                _sample_backward_channels[
                    ndim,
                    interp,
                    atomic,
                    grad_image_needed,
                    grad_coords_needed,
                    2,
                    layout,
                ](img_p, cs, gout_p, go, gstep, gimg_p, p.c, st, gc)
            else:
                _sample_backward_channels[
                    ndim,
                    interp,
                    atomic,
                    grad_image_needed,
                    grad_coords_needed,
                    1,
                    layout,
                ](img_p, cs, gout_p, go, gstep, gimg_p, p.c, st, gc)
        else:
            _sample_backward_channels[
                ndim, interp, atomic, grad_image_needed, grad_coords_needed, W, layout
            ](img_p, cs, gout_p, go, gstep, gimg_p, p.c, st, gc)
    comptime if grad_coords_needed:
        comptime for a in range(ndim):
            grad_coords[unsafe_offset=s * ndim + a] = gc[a]


# ---------------------------------------------------------------------------
# Insertion (scatter) and its backward
# ---------------------------------------------------------------------------


@always_inline
def _scatter[
    ndim: Int, interp: Int, atomic: Bool, W: Int
](img: F32Ptr, base: Int, v: SIMD[DType.float32, W], st: Stencil[ndim, interp]):
    """`img[base + offset : + W] += v * weight` over the stencil."""
    comptime for i in range(st.NT):
        var idx = base + st.offset[i]() * W
        var contrib = v * SIMD[DType.float32, W](st.weight[i]())
        comptime for k in range(W):
            _add[atomic](img, idx + k, contrib[k])


@always_inline
def _scatter_channels[
    ndim: Int, interp: Int, atomic: Bool, W: Int, layout: Int
](
    values: F32Ptr,
    vo: Int,
    vstep: Int,
    img: F32Ptr,
    cstride: Int,
    c: Int,
    st: Stencil[ndim, interp],
):
    for ch in range(c):
        _scatter[ndim, interp, atomic, W](
            img,
            ch * cstride * _step[layout, W](),
            values.unsafe_load[width=W](
                offset=vo + ch * vstep * _step[layout, W]()
            ),
            st,
        )


@always_inline
def _insert_one[
    ndim: Int,
    interp: Int,
    atomic: Bool = True,
    W: Int = 0,
    layout: Int = UNIT_X,
](
    values: Samples,
    coords: Coords,
    img: Image,
    wimg: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """Accumulate image += splat(values[s]) at coordinates[s]; weights += splat(1).

    Adds atomically unless the caller guarantees disjoint writes (see `_add`).
    `W` as in `_sample_one`. `img` must be contiguous and `wimg` the contiguous
    `(*spatial)` weights: a tap's voxel offset is the same in both. `layout` is
    `DENSE` if `values` and `coords` are contiguous too, else `UNIT_X`.
    """
    var st = Stencil[ndim, interp].__init__[layout](coords, s, img, p)
    if not st.inside:
        return
    # unpacked once per sample (see `_sample_one`)
    var v_p = values.ptr
    var vo = _sample_start[layout](values, s, s * p.c * p.inner)
    var vstep = _sample_step[layout](values)
    var img_p = img.ptr
    var cs = _channel_stride[layout](img, p)
    comptime if W == 0:
        if p.inner == 2:
            _scatter_channels[ndim, interp, atomic, 2, layout](
                v_p, vo, vstep, img_p, cs, p.c, st
            )
        else:
            _scatter_channels[ndim, interp, atomic, 1, layout](
                v_p, vo, vstep, img_p, cs, p.c, st
            )
    else:
        _scatter_channels[ndim, interp, atomic, W, layout](
            v_p, vo, vstep, img_p, cs, p.c, st
        )
    if p.has_weights != 0:
        comptime for i in range(st.NT):
            _add[atomic](wimg, st.offset[i](), st.weight[i]())


@always_inline
def _insert_backward_one[
    ndim: Int, interp: Int, layout: Int = UNIT_X
](
    values: Samples,
    coords: Coords,
    grad_img: Image,
    grad_wimg: F32Ptr,
    grad_values: F32Ptr,
    grad_coords: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """Adjoint of `_insert_one` for sample `s`.

    `grad_values[s]` gathers `grad_img` with the forward stencil (if
    `need_grad_values`); `grad_coords[s]` chains `grad_img` (and `grad_wimg`,
    if `has_grad_weights`) through the weights' coordinate derivatives (if
    `need_grad_coords`). `grad_img` must be contiguous, like `_insert_one`'s
    `img`; `layout` is `DENSE` if `values` and `coords` are too, else `UNIT_X`.
    """
    if p.need_grad_coords != 0:
        if p.need_grad_values != 0:
            _insert_backward_impl[ndim, interp, True, True, layout=layout](
                values,
                coords,
                grad_img,
                grad_wimg,
                grad_values,
                grad_coords,
                s,
                p,
            )
        else:
            _insert_backward_impl[ndim, interp, False, True, layout=layout](
                values,
                coords,
                grad_img,
                grad_wimg,
                grad_values,
                grad_coords,
                s,
                p,
            )
    else:
        _insert_backward_impl[ndim, interp, True, False, layout=layout](
            values, coords, grad_img, grad_wimg, grad_values, grad_coords, s, p
        )


@always_inline
def _insert_backward_taps[
    ndim: Int,
    interp: Int,
    grad_values_needed: Bool,
    grad_coords_needed: Bool,
    W: Int,
](
    values: F32Ptr,
    grad_img: F32Ptr,
    grad_values: F32Ptr,
    vo: Int,
    go: Int,
    base: Int,
    st: Stencil[ndim, interp],
    mut gc: Array[Float32, 3],
):
    """One channel of `_insert_backward_impl`: `values[vo : vo + W]` against the
    stencil at `grad_img[base + offset]`; the result goes to `grad_values[go]`."""
    var v = values.unsafe_load[width=W](offset=vo)
    var acc = SIMD[DType.float32, W](0)
    comptime for i in range(st.NT):
        var gi = grad_img.unsafe_load[width=W](offset=base + st.offset[i]() * W)
        acc += gi * SIMD[DType.float32, W](st.weight[i]())
        comptime if grad_coords_needed:
            var gi_dot_v = (gi * v).reduce_add()
            comptime for a in range(ndim):
                gc[a] += gi_dot_v * st.dweight[i, a]()
    comptime if grad_values_needed:
        grad_values.unsafe_store(offset=go, val=acc)


@always_inline
def _insert_backward_channels[
    ndim: Int,
    interp: Int,
    grad_values_needed: Bool,
    grad_coords_needed: Bool,
    W: Int,
    layout: Int,
](
    values: F32Ptr,
    vo: Int,
    vstep: Int,
    grad_img: F32Ptr,
    cstride: Int,
    grad_values: F32Ptr,
    o: Int,
    c: Int,
    st: Stencil[ndim, interp],
    mut gc: Array[Float32, 3],
):
    for ch in range(c):
        _insert_backward_taps[
            ndim, interp, grad_values_needed, grad_coords_needed, W
        ](
            values,
            grad_img,
            grad_values,
            vo + ch * vstep * _step[layout, W](),
            o + ch * W,
            ch * cstride * _step[layout, W](),
            st,
            gc,
        )


@always_inline
def _insert_backward_impl[
    ndim: Int,
    interp: Int,
    grad_values_needed: Bool,
    grad_coords_needed: Bool,
    W: Int = 0,
    layout: Int = UNIT_X,
](
    values: Samples,
    coords: Coords,
    grad_img: Image,
    grad_wimg: F32Ptr,
    grad_values: F32Ptr,
    grad_coords: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """`_insert_backward_one` with the `need_grad_*` flags fixed at compile time
    (see `_sample_backward_impl`). `W` as in `_sample_one`,
    `layout` as in `_insert_backward_one`."""
    var ci = p.c * p.inner
    var o = s * ci
    var st = Stencil[ndim, interp].__init__[layout](coords, s, grad_img, p)
    var gc = Array[Float32, 3](fill=0.0)
    if st.inside:
        # unpacked once per sample (see `_sample_one`)
        var v_p = values.ptr
        var vo = _sample_start[layout](values, s, o)
        var vstep = _sample_step[layout](values)
        var gimg_p = grad_img.ptr
        var cs = _channel_stride[layout](grad_img, p)
        comptime if W == 0:
            if p.inner == 2:
                _insert_backward_channels[
                    ndim, interp, grad_values_needed, grad_coords_needed, 2, layout
                ](v_p, vo, vstep, gimg_p, cs, grad_values, o, p.c, st, gc)
            else:
                _insert_backward_channels[
                    ndim, interp, grad_values_needed, grad_coords_needed, 1, layout
                ](v_p, vo, vstep, gimg_p, cs, grad_values, o, p.c, st, gc)
        else:
            _insert_backward_channels[
                ndim, interp, grad_values_needed, grad_coords_needed, W, layout
            ](v_p, vo, vstep, gimg_p, cs, grad_values, o, p.c, st, gc)
        comptime if grad_coords_needed:
            if p.has_grad_weights != 0:
                comptime for i in range(st.NT):
                    var gw = grad_wimg[unsafe_offset=st.offset[i]()]
                    comptime for a in range(ndim):
                        gc[a] += gw * st.dweight[i, a]()
    else:
        comptime if grad_values_needed:
            for j in range(ci):
                grad_values[unsafe_offset=o + j] = 0.0
    comptime if grad_coords_needed:
        comptime for a in range(ndim):
            grad_coords[unsafe_offset=s * ndim + a] = gc[a]
