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
from std.sys import is_gpu

from layout.layout import TensorLayout

from _common import (
    CUBIC,
    LINEAR,
    NEAREST,
    F32Ptr,
    InterpParams,
    Tensor,
    _add,
    _cubic_kernel,
    _cubic_kernel_derivative,
    _add_vector,
    _stride,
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

    For axis `a` and tap `k < T`: `off[a * 4 + k]` is the tap's offset in
    voxels in the image it was built for -- the index, clamped into the image,
    times that image's stride along `a` (see `_common.mojo`) --, `w[a * 4 + k]`
    its weight and `dw[a * 4 + k]` the weight's derivative w.r.t. the
    coordinate. Callers enumerate the `NT = T ** ndim` product taps with
    `comptime for i in range(NT)` and combine the per-axis entries through
    `offset[i]()`, `weight[i]()` and `dweight[i, axis]()`, whose indices are
    all compile-time constants.

    A stride the image's layout fixes at compile time (the unit x stride of a
    `DENSE` or `UNIT_X` launch) is a constant here, and the compiler sees that
    the taps along that axis are adjacent.
    """

    comptime T = _taps[Self.interp]()
    comptime NT = _ipow(Self.T, Self.ndim)

    var inside: Bool
    var off: Array[Int, 12]
    var w: Array[Float32, 12]
    var dw: Array[Float32, 12]

    @always_inline
    def __init__[
        CL: TensorLayout, IL: TensorLayout, //
    ](out self, coords: Tensor[CL], s: Int, img: Tensor[IL], p: InterpParams):
        """The stencil of sample `s` (`coords[s, :]`) in `img`."""
        self.inside = True
        self.off = Array[Int, 12](uninitialized=True)
        self.w = Array[Float32, 12](uninitialized=True)
        self.dw = Array[Float32, 12](uninitialized=True)

        var at = s * _stride[0](coords)
        var axis_step = _stride[1](coords)
        var base = Array[Int, 3](uninitialized=True)
        comptime for a in range(Self.ndim):
            var x = coords.unsafe_ptr()[unsafe_offset=at + a * axis_step]
            if not _inside(x, p.dim(a)):
                self.inside = False
                return
            base[a] = _base_index[Self.interp](x)
            _axis_weights[Self.interp, a](x, self.w, self.dw)

        # per-axis tap offsets, clamped into the image (see the module
        # docstring), so a product tap's offset is a plain sum of `ndim` of
        # these. The spatial axes of `img` are right-aligned: axis `a` is
        # image axis `4 - ndim + a`.
        comptime for a in range(Self.ndim):
            var d = p.dim(a)
            var stride = _stride[4 - Self.ndim + a](img)
            comptime for k in range(Self.T):
                var idx = base[a] + k
                if idx < 0:
                    idx = 0
                elif idx >= d:
                    idx = d - 1
                self.off[a * 4 + k] = idx * stride

    @always_inline
    def offset[i: Int](self) -> Int:
        """Voxel offset of product tap `i`."""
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
# `inner` (1 for a real image, 2 for complex) is the vector width `W` of the
# per-voxel loads and stores: a complex voxel is one 8-byte access rather than
# two 4-byte ones -- half the memory instructions and L1 wavefronts of the
# gathers, which are latency-bound. Offsets are counted in voxels and scaled by
# `W` where they address memory. The entry points leave `W = 0` and each core
# branches once (uniformly) on the runtime `p.inner` (see `_device.mojo` for why
# the GPU kernels are not specialised on it).
#
# The input tensors are unpacked into locals once per sample (their pointer and
# strides): the tap loops then work on plain pointers and integers, which no
# store can alias.
# ---------------------------------------------------------------------------


@always_inline
def _gather[
    ndim: Int, interp: Int, W: Int
](img: F32Ptr, base: Int, st: Stencil[ndim, interp]) -> SIMD[DType.float32, W]:
    """Sum over the stencil of the voxels at `img`'s `base + offset`, weighted."""
    var acc = SIMD[DType.float32, W](0)
    comptime for i in range(st.NT):
        acc += img.unsafe_load[width=W](
            offset=(base + st.offset[i]()) * W
        ) * SIMD[DType.float32, W](st.weight[i]())
    return acc


@always_inline
def _gather_channels[
    ndim: Int, interp: Int, W: Int
](
    img: F32Ptr,
    cstride: Int,
    dst: F32Ptr,
    o: Int,
    c: Int,
    st: Stencil[ndim, interp],
):
    """`dst[o + ch]` (voxels) = channel `ch` of `img` gathered, for every `ch`."""
    for ch in range(c):
        dst.unsafe_store(
            offset=(o + ch) * W,
            val=_gather[ndim, interp, W](img, ch * cstride, st),
        )


@always_inline
def _sample_one[
    IL: TensorLayout,
    CL: TensorLayout,
    //,
    ndim: Int,
    interp: Int,
    W: Int = 0,
    runs: Bool = True,
](img: Tensor[IL], coords: Tensor[CL], dst: F32Ptr, s: Int, p: InterpParams):
    """Write samples[s, :] = image interpolated at coordinates[s].

    `dst` is the contiguous `(n, c)` output. `W` is the vector width of a voxel
    (`p.inner`), or 0 to branch on `p.inner` at runtime. `runs`: whether the
    image may be channels-last (see "Channels-last pixels"); False leaves that
    path out of the kernel, and with it its registers.
    """
    var o = s * p.c
    var st = Stencil[ndim, interp](coords, s, img, p)
    if not st.inside:
        for j in range(p.c * p.inner):
            dst[unsafe_offset=o * p.inner + j] = 0.0
        return
    var img_p = img.unsafe_ptr()
    var width = _runs_of[ndim, runs](img, img, p)
    if width != 0:
        var at = o * p.inner
        var run = p.c * p.inner
        if width == 4:
            _gather_run[ndim, interp, 4](img_p, p.inner, dst, at, run, st)
        elif width == 2:
            _gather_run[ndim, interp, 2](img_p, p.inner, dst, at, run, st)
        else:
            _gather_run[ndim, interp, 1](img_p, p.inner, dst, at, run, st)
        return
    var cs = _stride[0](img)
    comptime if W == 0:
        if p.inner == 2:
            _gather_channels[ndim, interp, 2](img_p, cs, dst, o, p.c, st)
        else:
            _gather_channels[ndim, interp, 1](img_p, cs, dst, o, p.c, st)
    else:
        _gather_channels[ndim, interp, W](img_p, cs, dst, o, p.c, st)


@always_inline
def _sample_backward_one[
    IL: TensorLayout,
    CL: TensorLayout,
    SL: TensorLayout,
    //,
    ndim: Int,
    interp: Int,
    atomic: Bool = True,
    runs: Bool = True,
](
    img: Tensor[IL],
    coords: Tensor[CL],
    grad_out: Tensor[SL],
    grad_img: Tensor[IL],
    grad_coords: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """Adjoint of `_sample_one` for sample `s` (`runs` as there).

    `grad_img` has `img`'s layout (the stencil is built for `img`);
    `grad_coords` is the contiguous `(n, ndim)` output.

    Splats `grad_out[s]` into `grad_img` (if `need_grad_image`; atomically unless
    the caller guarantees disjoint writes, see `_add`) and writes
    `grad_coords[s]` = d(loss)/d(coordinates[s]) via the analytical spatial
    derivative of the interpolant (if `need_grad_coords`).
    """
    if p.need_grad_coords != 0:
        if p.need_grad_image != 0:
            _sample_backward_impl[ndim, interp, atomic, True, True, runs=runs](
                img, coords, grad_out, grad_img, grad_coords, s, p
            )
        else:
            _sample_backward_impl[ndim, interp, atomic, False, True, runs=runs](
                img, coords, grad_out, grad_img, grad_coords, s, p
            )
    else:
        _sample_backward_impl[ndim, interp, atomic, True, False, runs=runs](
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
    """One channel of `_sample_backward_impl`: the voxel `grad_out[go]` against
    the stencil at `img`'s `base + offset`."""
    var g = grad_out.unsafe_load[width=W](offset=go * W)
    comptime for i in range(st.NT):
        var idx = (base + st.offset[i]()) * W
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
        ](img, grad_out, grad_img, go + ch * gstep, ch * cstride, st, gc)


# ---------------------------------------------------------------------------
# Channels-last pixels
#
# In a channels-last image (channel stride one voxel) a pixel's channels are
# one run of `c * inner` floats. Looping over channels outside the taps, as the
# planar cores above do, would fetch every sector of the stencil once per
# channel: L1 can't keep them between passes, so a GPU would move the stencil
# through L2 `c` times (with 8 channels, ~3x the sectors of a planar image),
# and a scatter would pile a channel's atomics onto the sectors the last
# channel just used. These cores loop over the taps inside, `RUN_CHUNK` floats
# of the run (a 32-byte sector) at a time, in pieces of the widest vector the
# run is aligned to (`_run_width`: 4, 2 or 1 floats): every sector is fetched
# once, with a quarter of the load instructions, and on sm_90+ a quarter of the
# gradient's atomics. A chunk's pieces past the end of the run are not touched,
# so on a GPU any channel count takes this path. On the CPU a run that must be
# moved a float at a time (an odd one) takes the planar loop instead: its
# caches keep the stencil's lines between channels, and the per-float guards
# made it ~25% slower (3-channel bicubic).
# ---------------------------------------------------------------------------


comptime RUN_CHUNK[LW: Int] = 8 if LW > 1 else 4
"""The floats of a pixel's run that one pass over the taps covers, moved `LW`
at a time: a 32-byte sector, or 4 floats one at a time (fewer of a 3-channel
run's lanes idle). Wider chunks were slower on Metal (4-channel bicubic, 2.4
against 5.5 ms)."""


@always_inline
def _is_pixel_run[IL: TensorLayout, //](img: Tensor[IL], p: InterpParams) -> Bool:
    """Whether `img` is channels-last: more than one channel, one voxel apart."""
    return p.c > 1 and _stride[0](img) == 1


@always_inline
def _run_width[
    IL: TensorLayout, //, ndim: Int
](t: Tensor[IL], p: InterpParams) -> Int:
    """4, 2 or 1: the widest vector that every tap's run of `t` is made of.

    A run starts at the base address plus a sum of spatial strides, so its
    pieces are aligned if those are; and its length must be a multiple of the
    width, so that a piece is wholly inside the run or wholly past its end.
    """
    var address = Int(t.unsafe_ptr().unsafe_offset(0))
    comptime for halvings in range(2):
        comptime width = 4 >> halvings
        if (p.c * p.inner) % width == 0 and address % (4 * width) == 0:
            var aligned = True
            comptime for a in range(ndim):
                if (_stride[4 - ndim + a](t) * p.inner) % width != 0:
                    aligned = False
            if aligned:
                return width
    return 1


@always_inline
def _runs_of[
    IL: TensorLayout, //, ndim: Int, runs: Bool
](img: Tensor[IL], also: Tensor[IL], p: InterpParams) -> Int:
    """The piece width a sample moves `img`'s (and `also`'s) pixel runs in, or 0
    if it takes the planar loop (see above). `runs` as in `_sample_one`."""
    comptime if not runs:
        return 0
    if not _is_pixel_run(img, p):
        return 0
    var width = min(_run_width[ndim](img, p), _run_width[ndim](also, p))
    comptime if not is_gpu():
        if width == 1:
            return 0
    return width


@always_inline
def _load_run[
    LW: Int
](p: F32Ptr, at: Int, left: Int) -> SIMD[DType.float32, RUN_CHUNK[LW]]:
    """The `RUN_CHUNK[LW]` floats at `p + at`, `LW` at a time; those from
    `left` on (a multiple of `LW`) are not read, and are 0."""
    var v = SIMD[DType.float32, RUN_CHUNK[LW]](0)
    comptime for q in range(RUN_CHUNK[LW] // LW):
        comptime o = q * LW
        if o < left:
            var piece = p.unsafe_load[width=LW, alignment = 4 * LW](
                offset=at + o
            )
            comptime for k in range(LW):
                v[o + k] = piece[k]
    return v


@always_inline
def _add_run[
    atomic: Bool, LW: Int
](p: F32Ptr, at: Int, left: Int, v: SIMD[DType.float32, RUN_CHUNK[LW]]):
    """`p[at : at + left] += v[:left]`, `LW` floats at a time (see `_add`)."""
    comptime for q in range(RUN_CHUNK[LW] // LW):
        comptime o = q * LW
        if o < left:
            _add_vector[atomic, LW](p, at + o, v.slice[LW, offset=o]())


@always_inline
def _gather_run[
    ndim: Int, interp: Int, LW: Int
](
    img: F32Ptr,
    inner: Int,
    dst: F32Ptr,
    o: Int,
    run: Int,
    st: Stencil[ndim, interp],
):
    """`dst[o : o + run]` (floats) = the pixel runs of `img` gathered."""
    for j0 in range(0, run, RUN_CHUNK[LW]):
        var left = run - j0
        var acc = SIMD[DType.float32, RUN_CHUNK[LW]](0)
        comptime for i in range(st.NT):
            acc += _load_run[LW](
                img, st.offset[i]() * inner + j0, left
            ) * SIMD[DType.float32, RUN_CHUNK[LW]](st.weight[i]())
        comptime for k in range(RUN_CHUNK[LW]):
            if k < left:
                dst[unsafe_offset=o + j0 + k] = acc[k]


@always_inline
def _sample_backward_run[
    ndim: Int,
    interp: Int,
    atomic: Bool,
    grad_image_needed: Bool,
    grad_coords_needed: Bool,
    LW: Int,
](
    img: F32Ptr,
    inner: Int,
    grad_out: F32Ptr,
    go: Int,
    gstep: Int,
    grad_img: F32Ptr,
    run: Int,
    st: Stencil[ndim, interp],
    mut gc: Array[Float32, 3],
):
    """`_sample_backward_channels` for a channels-last image.

    Float `j` of a run is part `j % inner` of channel `j // inner`.
    """
    var part = inner - 1  # inner is 1 or 2: j // inner == j >> part
    for j0 in range(0, run, RUN_CHUNK[LW]):
        var left = run - j0
        var g = SIMD[DType.float32, RUN_CHUNK[LW]](0)
        comptime for k in range(RUN_CHUNK[LW]):
            if k < left:
                var j = j0 + k
                g[k] = grad_out[
                    unsafe_offset=(go + (j >> part) * gstep) * inner + (j & part)
                ]
        comptime for i in range(st.NT):
            var at = st.offset[i]() * inner + j0
            comptime if grad_image_needed:
                _add_run[atomic, LW](
                    grad_img,
                    at,
                    left,
                    g * SIMD[DType.float32, RUN_CHUNK[LW]](st.weight[i]()),
                )
            comptime if grad_coords_needed:
                var gv = (g * _load_run[LW](img, at, left)).reduce_add()
                comptime for a in range(ndim):
                    gc[a] += gv * st.dweight[i, a]()


@always_inline
def _sample_backward_planar[
    ndim: Int,
    interp: Int,
    atomic: Bool,
    grad_image_needed: Bool,
    grad_coords_needed: Bool,
    W: Int,
](
    img: F32Ptr,
    cs: Int,
    gout: F32Ptr,
    go: Int,
    gstep: Int,
    gimg: F32Ptr,
    c: Int,
    st: Stencil[ndim, interp],
    mut gc: Array[Float32, 3],
    inner: Int,
):
    """`_sample_backward_channels` at the voxel width `W`, or `inner` if 0."""
    comptime if W == 0:
        if inner == 2:
            _sample_backward_channels[
                ndim, interp, atomic, grad_image_needed, grad_coords_needed, 2
            ](img, cs, gout, go, gstep, gimg, c, st, gc)
        else:
            _sample_backward_channels[
                ndim, interp, atomic, grad_image_needed, grad_coords_needed, 1
            ](img, cs, gout, go, gstep, gimg, c, st, gc)
    else:
        _sample_backward_channels[
            ndim, interp, atomic, grad_image_needed, grad_coords_needed, W
        ](img, cs, gout, go, gstep, gimg, c, st, gc)


@always_inline
def _sample_backward_impl[
    IL: TensorLayout,
    CL: TensorLayout,
    SL: TensorLayout,
    //,
    ndim: Int,
    interp: Int,
    atomic: Bool,
    grad_image_needed: Bool,
    grad_coords_needed: Bool,
    W: Int = 0,
    runs: Bool = True,
](
    img: Tensor[IL],
    coords: Tensor[CL],
    grad_out: Tensor[SL],
    grad_img: Tensor[IL],
    grad_coords: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """`_sample_backward_one` with the `need_grad_*` flags fixed at compile time.

    The two gradients need very different register budgets (the coordinate
    gradient carries `ndim` weight derivatives per tap), so a GPU kernel
    specialised on the flags it actually needs runs at a higher occupancy
    than one holding both paths behind a runtime branch. `W` and `runs` as in
    `_sample_one`.
    """
    var st = Stencil[ndim, interp](coords, s, img, p)
    var gc = Array[Float32, 3](fill=0.0)
    if st.inside:
        var img_p = img.unsafe_ptr()
        var cs = _stride[0](img)
        var gout_p = grad_out.unsafe_ptr()
        var go = s * _stride[0](grad_out)
        var gstep = _stride[1](grad_out)
        var gimg_p = grad_img.unsafe_ptr()
        var width = _runs_of[ndim, runs](
            img, grad_img if grad_image_needed else img, p
        )
        if width != 0:
            var run = p.c * p.inner
            if width == 4:
                _sample_backward_run[
                    ndim, interp, atomic, grad_image_needed, grad_coords_needed, 4
                ](img_p, p.inner, gout_p, go, gstep, gimg_p, run, st, gc)
            elif width == 2:
                _sample_backward_run[
                    ndim, interp, atomic, grad_image_needed, grad_coords_needed, 2
                ](img_p, p.inner, gout_p, go, gstep, gimg_p, run, st, gc)
            else:
                _sample_backward_run[
                    ndim, interp, atomic, grad_image_needed, grad_coords_needed, 1
                ](img_p, p.inner, gout_p, go, gstep, gimg_p, run, st, gc)
        else:
            _sample_backward_planar[
                ndim, interp, atomic, grad_image_needed, grad_coords_needed, W
            ](img_p, cs, gout_p, go, gstep, gimg_p, p.c, st, gc, p.inner)
    comptime if grad_coords_needed:
        comptime for a in range(ndim):
            grad_coords[unsafe_offset=s * ndim + a] = gc[a]


# ---------------------------------------------------------------------------
# Insertion (scatter) and its backward
#
# The image an insertion writes, and the image gradient its backward reads,
# are contiguous (`DenseImage`); so are the weights, and a tap's voxel offset in
# the image's spatial axes is its offset in the weights.
# ---------------------------------------------------------------------------


@always_inline
def _scatter[
    ndim: Int, interp: Int, atomic: Bool, W: Int
](img: F32Ptr, base: Int, v: SIMD[DType.float32, W], st: Stencil[ndim, interp]):
    """`img[base + offset] += v * weight` over the stencil (voxel offsets)."""
    comptime for i in range(st.NT):
        var idx = (base + st.offset[i]()) * W
        var contrib = v * SIMD[DType.float32, W](st.weight[i]())
        comptime for k in range(W):
            _add[atomic](img, idx + k, contrib[k])


@always_inline
def _scatter_channels[
    ndim: Int, interp: Int, atomic: Bool, W: Int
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
            ch * cstride,
            values.unsafe_load[width=W](offset=(vo + ch * vstep) * W),
            st,
        )


@always_inline
def _insert_one[
    SL: TensorLayout,
    CL: TensorLayout,
    IL: TensorLayout,
    //,
    ndim: Int,
    interp: Int,
    atomic: Bool = True,
    W: Int = 0,
](
    values: Tensor[SL],
    coords: Tensor[CL],
    img: Tensor[IL],
    wimg: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """Accumulate image += splat(values[s]) at coordinates[s]; weights += splat(1).

    Adds atomically unless the caller guarantees disjoint writes (see `_add`).
    `W` as in `_sample_one`. `img` is contiguous and `wimg` the contiguous
    `(*spatial)` weights.
    """
    var st = Stencil[ndim, interp](coords, s, img, p)
    if not st.inside:
        return
    var v_p = values.unsafe_ptr()
    var vo = s * _stride[0](values)
    var vstep = _stride[1](values)
    var img_p = img.unsafe_ptr()
    var cs = _stride[0](img)
    comptime if W == 0:
        if p.inner == 2:
            _scatter_channels[ndim, interp, atomic, 2](
                v_p, vo, vstep, img_p, cs, p.c, st
            )
        else:
            _scatter_channels[ndim, interp, atomic, 1](
                v_p, vo, vstep, img_p, cs, p.c, st
            )
    else:
        _scatter_channels[ndim, interp, atomic, W](
            v_p, vo, vstep, img_p, cs, p.c, st
        )
    if p.has_weights != 0:
        comptime for i in range(st.NT):
            _add[atomic](wimg, st.offset[i](), st.weight[i]())


@always_inline
def _insert_backward_one[
    SL: TensorLayout, CL: TensorLayout, IL: TensorLayout, //, ndim: Int, interp: Int
](
    values: Tensor[SL],
    coords: Tensor[CL],
    grad_img: Tensor[IL],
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
    `need_grad_coords`). `grad_img` is contiguous, like `_insert_one`'s `img`.
    """
    if p.need_grad_coords != 0:
        if p.need_grad_values != 0:
            _insert_backward_impl[ndim, interp, True, True](
                values, coords, grad_img, grad_wimg, grad_values, grad_coords, s, p
            )
        else:
            _insert_backward_impl[ndim, interp, False, True](
                values, coords, grad_img, grad_wimg, grad_values, grad_coords, s, p
            )
    else:
        _insert_backward_impl[ndim, interp, True, False](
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
    """One channel of `_insert_backward_impl`: the voxel `values[vo]` against the
    stencil at `grad_img`'s `base + offset`; the result goes to `grad_values[go]`.
    """
    var v = values.unsafe_load[width=W](offset=vo * W)
    var acc = SIMD[DType.float32, W](0)
    comptime for i in range(st.NT):
        var gi = grad_img.unsafe_load[width=W](offset=(base + st.offset[i]()) * W)
        acc += gi * SIMD[DType.float32, W](st.weight[i]())
        comptime if grad_coords_needed:
            var gi_dot_v = (gi * v).reduce_add()
            comptime for a in range(ndim):
                gc[a] += gi_dot_v * st.dweight[i, a]()
    comptime if grad_values_needed:
        grad_values.unsafe_store(offset=go * W, val=acc)


@always_inline
def _insert_backward_channels[
    ndim: Int,
    interp: Int,
    grad_values_needed: Bool,
    grad_coords_needed: Bool,
    W: Int,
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
            vo + ch * vstep,
            o + ch,
            ch * cstride,
            st,
            gc,
        )


@always_inline
def _insert_backward_impl[
    SL: TensorLayout,
    CL: TensorLayout,
    IL: TensorLayout,
    //,
    ndim: Int,
    interp: Int,
    grad_values_needed: Bool,
    grad_coords_needed: Bool,
    W: Int = 0,
](
    values: Tensor[SL],
    coords: Tensor[CL],
    grad_img: Tensor[IL],
    grad_wimg: F32Ptr,
    grad_values: F32Ptr,
    grad_coords: F32Ptr,
    s: Int,
    p: InterpParams,
):
    """`_insert_backward_one` with the `need_grad_*` flags fixed at compile time
    (see `_sample_backward_impl`). `W` as in `_sample_one`."""
    var o = s * p.c
    var st = Stencil[ndim, interp](coords, s, grad_img, p)
    var gc = Array[Float32, 3](fill=0.0)
    if st.inside:
        var v_p = values.unsafe_ptr()
        var vo = s * _stride[0](values)
        var vstep = _stride[1](values)
        var gimg_p = grad_img.unsafe_ptr()
        var cs = _stride[0](grad_img)
        comptime if W == 0:
            if p.inner == 2:
                _insert_backward_channels[
                    ndim, interp, grad_values_needed, grad_coords_needed, 2
                ](v_p, vo, vstep, gimg_p, cs, grad_values, o, p.c, st, gc)
            else:
                _insert_backward_channels[
                    ndim, interp, grad_values_needed, grad_coords_needed, 1
                ](v_p, vo, vstep, gimg_p, cs, grad_values, o, p.c, st, gc)
        else:
            _insert_backward_channels[
                ndim, interp, grad_values_needed, grad_coords_needed, W
            ](v_p, vo, vstep, gimg_p, cs, grad_values, o, p.c, st, gc)
        comptime if grad_coords_needed:
            if p.has_grad_weights != 0:
                comptime for i in range(st.NT):
                    var gw = grad_wimg[unsafe_offset=st.offset[i]()]
                    comptime for a in range(ndim):
                        gc[a] += gw * st.dweight[i, a]()
    else:
        comptime if grad_values_needed:
            for j in range(p.c * p.inner):
                grad_values[unsafe_offset=o * p.inner + j] = 0.0
    comptime if grad_coords_needed:
        comptime for a in range(ndim):
            grad_coords[unsafe_offset=s * ndim + a] = gc[a]
