"""Resample frames through a smooth deformation field (`apply_deformation_field`).

Each output pixel `(y, x)` of frame `f` is frame `f` sampled at
`(y + sy, x + sx)`, where `(sy, sx)` is the cubic spline of frame `f`'s shift
control points evaluated at the pixel, exactly (`teamtomo_spline`, i.e.
torch-cubic-spline-grids' semantics, with the grid spanning the image: control
point `(0, 0)` sits on pixel `(0, 0)` and `(nh - 1, nw - 1)` on
`(H - 1, W - 1)`). The corrected frames are written out and/or summed, in one
pass, with the field never materialised per pixel.

Sampling is `sample_image_2d`'s: zero outside `[0, D - 1]` on either axis, taps
clamped to the border, bilinear or bicubic (Keys, `CUBIC_A`, i.e. torch's).

Layouts (C-contiguous float32):

    frames  (T, H, W)
    shifts  (T, 2, nh, nw)   control points of each frame's (y, x) shift, pixels
    out     (T, H, W)        corrected frames         (if WRITE)
    acc     (H, W)           sum of corrected frames  (if SUM)

Evaluating the field. All pixels of a row share their y weights, and all
pixels of a row in one knot interval of x share the 4 control points the
spline is a cubic of there. So for each row and frame the field is first
reduced to a table of cubics, one per x knot interval and shift component
(`_row_polynomial`: contract the y axis, pad, multiply by the basis matrix),
and each pixel then costs one Horner evaluation per component instead of a
16-tap contraction. The GPU kernel builds the table of its row in threadgroup
memory, double-buffered so that one barrier per frame suffices; the CPU kernel
builds it in a buffer of the worker that owns the row, then runs the row `VW`
pixels at a time.
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from max.gpu import block_idx, thread_idx
from std.math import floor
from std.memory import AddressSpace, stack_allocation
from std.python import PythonObject
from std.sys import simd_width_of

from max.gpu import barrier

from teamtomo_spline import (
    F32Ptr,
    I4,
    W4,
    axis_weights,
    fold_taps,
    interval_polynomial,
    knot_interval,
)

from _common import BLOCK, CUBIC, CUBIC_A, LINEAR

# Pixels per CPU vector (two registers' worth: independent chains for the
# 16 gathered taps of a bicubic sample).
comptime VW = 2 * simd_width_of[DType.float32]()
comptime I32Ptr = Pointer[Scalar[DType.int32], UntrackedOrigin[mut=True]]

# Most x knot intervals (`nw - 1`) a GPU row table holds: 2 buffers x 2 shift
# components x 4 coefficients each. The Python dispatch leaves finer fields to
# the torch backend (`deformation._MAX_GPU_INTERVALS`).
comptime MAX_GPU_INTERVALS = 128
comptime GPU_TABLE = 2 * 2 * MAX_GPU_INTERVALS * 4


@fieldwise_init
struct DeformParams(Copyable, DevicePassable, Movable):
    """Scalar parameters of a launch, read by name from Python's `DeformParams`.
    """

    comptime device_type = Self

    var t: Int64  # frames
    var h: Int64  # frame height / width
    var w: Int64
    var nh: Int64  # control points of the shift field, per frame
    var nw: Int64
    var threads: Int64  # CPU only: torch.get_num_threads()
    # backward only: which outputs have a cotangent
    var has_grad_out: Int64
    var has_grad_acc: Int64

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "DeformParams"

    @always_inline
    def intervals(self) -> Int:
        """x knot intervals of the field (one for a single control point in x).
        """
        return max(Int(self.nw) - 1, 1)


def read_deform_params(p: PythonObject) raises -> DeformParams:
    return DeformParams(
        Int64(Int(py=p.t)),
        Int64(Int(py=p.h)),
        Int64(Int(py=p.w)),
        Int64(Int(py=p.nh)),
        Int64(Int(py=p.nw)),
        Int64(Int(py=p.threads)),
        Int64(Int(py=p.has_grad_out)),
        Int64(Int(py=p.has_grad_acc)),
    )


# ---------------------------------------------------------------------------
# The field: per-row tables of cubics in x
# ---------------------------------------------------------------------------


@always_inline
def _row_weights[kind: Int](y: Int, p: DeformParams, mut wy: W4, mut offy: I4):
    """y weights and offsets (`* nw`) of row `y` into a frame's control points.
    """
    var h = Int(p.h)
    axis_weights[kind](
        Float32(y) / Float32(max(h - 1, 1)), Int(p.nh), Int(p.nw), wy, offy
    )


@always_inline
def _row_polynomial[
    kind: Int
](shifts: F32Ptr, base: Int, i: Int, nw: Int, wy: W4, offy: I4) -> W4:
    """Cubic in `t` of one shift component on x knot interval `i` of a row.

    `base` is the offset of the component's `(nh, nw)` control points; `wy`,
    `offy` the row's y weights (`_row_weights`).
    """
    var v = W4(0)
    comptime for k in range(4):
        var col = min(max(i - 1 + k, 0), nw - 1)
        var s: Float32 = 0.0
        comptime for j in range(4):
            s += wy[j] * shifts[unsafe_offset=base + Int(offy[j]) + col]
        v[k] = s
    if nw == 1:  # constant in x
        return W4(v[0], 0.0, 0.0, 0.0)
    return interval_polynomial[kind](fold_taps(v, i, nw))


@always_inline
def _x_interval(x: Int, p: DeformParams, mut i: Int, mut t: Float32):
    """x knot interval of column `x` and the position in it."""
    var nw = Int(p.nw)
    if nw == 1:
        i = 0
        t = 0.0
        return
    knot_interval(Float32(x) / Float32(max(Int(p.w) - 1, 1)), nw, i, t)


@always_inline
def _horner[w: Int](c: W4, t: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    return ((c[3] * t + c[2]) * t + c[1]) * t + c[0]


# ---------------------------------------------------------------------------
# Sampling, `sample_image_2d` semantics, `w` pixels at once
# ---------------------------------------------------------------------------


# The Keys weights of the taps at offsets -1, 0, 1, 2 as cubics in `t`: the
# weights are `KEYS_0 + KEYS_1 t + KEYS_2 t^2 + KEYS_3 t^3`.
comptime KEYS_0 = W4(0.0, 1.0, 0.0, 0.0)
comptime KEYS_1 = W4(CUBIC_A, 0.0, -CUBIC_A, 0.0)
comptime KEYS_2 = W4(
    -2.0 * CUBIC_A, -(CUBIC_A + 3.0), 2.0 * CUBIC_A + 3.0, CUBIC_A
)
comptime KEYS_3 = W4(CUBIC_A, CUBIC_A + 2.0, -(CUBIC_A + 2.0), -CUBIC_A)


@always_inline
def _cubic_taps[
    w: Int
](t: SIMD[DType.float32, w]) -> Array[SIMD[DType.float32, w], 4]:
    """Keys weights of the taps at offsets -1, 0, 1, 2 from `floor(x)`.

    `t = x - floor(x)`. The same values as `_common._cubic_kernel(t + 1 - k)`,
    branch-free: on each tap the kernel's argument stays on one piece of it, a
    fixed cubic in `t`.
    """
    var out = Array[SIMD[DType.float32, w], 4](fill=SIMD[DType.float32, w](0))
    comptime for k in range(4):
        out[k] = ((KEYS_3[k] * t + KEYS_2[k]) * t + KEYS_1[k]) * t + KEYS_0[k]
    return out^


@always_inline
def _sample[
    interp: Int, w: Int
](
    img: F32Ptr,
    h: Int,
    wd: Int,
    cy: SIMD[DType.float32, w],
    cx: SIMD[DType.float32, w],
) -> SIMD[DType.float32, w]:
    """Frame `img` (h, wd) at `(cy, cx)`; zero outside, taps clamped to the border.
    """
    comptime FV = SIMD[DType.float32, w]
    comptime IV = SIMD[DType.int32, w]
    var inside = (
        cy.ge(0.0) & cy.le(Float32(h - 1)) & cx.ge(0.0) & cx.le(Float32(wd - 1))
    )
    # keep lanes far outside (or NaN) finite before the integer conversion;
    # they are zeroed at the end
    var fy = floor(max(min(cy, Float32(h)), -2.0))
    var fx = floor(max(min(cx, Float32(wd)), -2.0))
    var ty = cy - fy
    var tx = cx - fx
    var iy = fy.cast[DType.int32]()
    var ix = fx.cast[DType.int32]()
    var hi_y = IV(h - 1)
    var hi_x = IV(wd - 1)
    var v = FV(0)
    comptime if interp == LINEAR:
        var x0 = min(max(ix, 0), hi_x)
        var x1 = min(max(ix + 1, 0), hi_x)
        var r0 = min(max(iy, 0), hi_y) * Int32(wd)
        var r1 = min(max(iy + 1, 0), hi_y) * Int32(wd)
        var top = (1.0 - tx) * img.unsafe_gather(
            r0 + x0
        ) + tx * img.unsafe_gather(r0 + x1)
        var bot = (1.0 - tx) * img.unsafe_gather(
            r1 + x0
        ) + tx * img.unsafe_gather(r1 + x1)
        v = (1.0 - ty) * top + ty * bot
    else:
        var wy = _cubic_taps[w](ty)
        var wx = _cubic_taps[w](tx)
        var cols = Array[IV, 4](fill=IV(0))
        comptime for k in range(4):
            cols[k] = min(max(ix + Int32(k - 1), 0), hi_x)
        comptime for j in range(4):
            var r = min(max(iy + Int32(j - 1), 0), hi_y) * Int32(wd)
            var row = FV(0)
            comptime for k in range(4):
                row += wx[k] * img.unsafe_gather(r + cols[k])
            v += wy[j] * row
    return inside.select(v, FV(0))


# ---------------------------------------------------------------------------
# CPU: one row, every frame
# ---------------------------------------------------------------------------


@always_inline
def _pixels[
    interp: Int, write: Bool, sum: Bool, w: Int
](
    x: Int,
    f: Int,
    fy: Float32,
    img: F32Ptr,
    h: Int,
    wd: Int,
    out_row: F32Ptr,
    acc_row: F32Ptr,
    x_interval: I32Ptr,
    x_t: F32Ptr,
    table: F32Ptr,
    n_int: Int,
):
    """Pixels `x ..< x + w` of a row of frame `f` (`img`): shift, sample, store.
    """
    comptime FV = SIMD[DType.float32, w]
    var it = x_interval.unsafe_load[width=w](x)
    var t = x_t.unsafe_load[width=w](x)
    var sy: FV
    var sx: FV
    var first = Int(it[0])
    if Int(it[w - 1]) == first:  # one knot interval: the usual case
        sy = _horner[w](table.unsafe_load[width=4](4 * first), t)
        sx = _horner[w](table.unsafe_load[width=4](4 * (n_int + first)), t)
    else:
        var o = it * 4
        sy = (
            (table.unsafe_gather(o + 3) * t + table.unsafe_gather(o + 2)) * t
            + table.unsafe_gather(o + 1)
        ) * t + table.unsafe_gather(o)
        o += Int32(4 * n_int)
        sx = (
            (table.unsafe_gather(o + 3) * t + table.unsafe_gather(o + 2)) * t
            + table.unsafe_gather(o + 1)
        ) * t + table.unsafe_gather(o)
    var xs = FV(Float32(x))
    comptime for lane in range(w):
        xs[lane] += Float32(lane)
    var v = _sample[interp, w](img, h, wd, sy + fy, sx + xs)
    comptime if write:
        out_row.unsafe_store(x, v)
    comptime if sum:
        if f == 0:
            acc_row.unsafe_store(x, v)
        else:
            acc_row.unsafe_store(x, acc_row.unsafe_load[width=w](x) + v)


@always_inline
def deform_row_cpu[
    kind: Int, interp: Int, write: Bool, sum: Bool
](
    y: Int,
    frames: F32Ptr,
    shifts: F32Ptr,
    dst: F32Ptr,
    acc: F32Ptr,
    x_interval: I32Ptr,
    x_t: F32Ptr,
    table: F32Ptr,
    p: DeformParams,
):
    """Row `y` of every frame (written to `dst`) and of their sum (to `acc`).

    `x_interval`, `x_t` hold each column's x knot interval and position in it
    (`_x_interval`); `table` has room for `2 * 4 * p.intervals()` floats.
    """
    var T = Int(p.t)
    var h = Int(p.h)
    var wd = Int(p.w)
    var nh = Int(p.nh)
    var nw = Int(p.nw)
    var n_int = p.intervals()
    var plane = h * wd
    var wy = W4(0)
    var offy = I4(0)
    _row_weights[kind](y, p, wy, offy)
    var fy = Float32(y)
    var row = y * wd
    var n_vec = wd - wd % VW

    for f in range(T):
        var base = f * 2 * nh * nw
        for c in range(2):
            for i in range(n_int):
                table.unsafe_store(
                    4 * (c * n_int + i),
                    _row_polynomial[kind](
                        shifts, base + c * nh * nw, i, nw, wy, offy
                    ),
                )
        var x = 0
        var img = frames.unsafe_offset(f * plane)
        var out_row = dst.unsafe_offset(f * plane + row)
        while x < n_vec:
            _pixels[interp, write, sum, VW](
                x,
                f,
                fy,
                img,
                h,
                wd,
                out_row,
                acc.unsafe_offset(row),
                x_interval,
                x_t,
                table,
                n_int,
            )
            x += VW
        while x < wd:
            _pixels[interp, write, sum, 1](
                x,
                f,
                fy,
                img,
                h,
                wd,
                out_row,
                acc.unsafe_offset(row),
                x_interval,
                x_t,
                table,
                n_int,
            )
            x += 1


# ---------------------------------------------------------------------------
# GPU: one thread per pixel, every frame; a block is part of one row
# ---------------------------------------------------------------------------


@always_inline
def _sample_scalar[
    interp: Int
](img: F32Ptr, h: Int32, wd: Int32, cy: Float32, cx: Float32) -> Float32:
    """`_sample` for one pixel, on raw (device) memory.

    Index arithmetic is 32-bit (frames hold fewer than 2**31 pixels): GPUs
    emulate 64-bit integer multiplies and compares with several instructions.
    """
    if not (
        cy >= 0.0
        and cy <= Float32(h - 1)
        and cx >= 0.0
        and cx <= Float32(wd - 1)
    ):
        return 0.0
    var fy = floor(cy)
    var fx = floor(cx)
    var ty = cy - fy
    var tx = cx - fx
    var iy = Int32(fy)
    var ix = Int32(fx)
    comptime if interp == LINEAR:
        var x1 = min(ix + 1, wd - 1)
        var r0 = iy * wd
        var r1 = min(iy + 1, h - 1) * wd
        var top = (1.0 - tx) * img[unsafe_offset=Int(r0 + ix)] + tx * img[
            unsafe_offset=Int(r0 + x1)
        ]
        var bot = (1.0 - tx) * img[unsafe_offset=Int(r1 + ix)] + tx * img[
            unsafe_offset=Int(r1 + x1)
        ]
        return (1.0 - ty) * top + ty * bot
    else:
        var wy = _cubic_taps[1](ty)
        var wx = _cubic_taps[1](tx)
        comptime I32x4 = SIMD[DType.int32, 4]
        var cols = min(max(I32x4(ix) + I32x4(-1, 0, 1, 2), 0), wd - 1)
        var rows = min(max(I32x4(iy) + I32x4(-1, 0, 1, 2), 0), h - 1) * wd
        var v: Float32 = 0.0
        comptime for j in range(4):
            var row: Float32 = 0.0
            comptime for k in range(4):
                row += wx[k][0] * img[unsafe_offset=Int(rows[j] + cols[k])]
            v += wy[j][0] * row
        return v


def deform_kernel[
    kind: Int, interp: Int, write: Bool, sum: Bool
](frames: F32Ptr, shifts: F32Ptr, dst: F32Ptr, acc: F32Ptr, p: DeformParams,):
    """Launched on a `(ceil(W / BLOCK), H)` grid of `BLOCK` threads.

    Every thread of a block takes part in the row table and its barriers, those
    past the end of the row too; only the pixel work is guarded.
    """
    var T = Int(p.t)
    var h = Int(p.h)
    var wd = Int(p.w)
    var nh = Int(p.nh)
    var nw = Int(p.nw)
    var n_int = p.intervals()
    var plane = h * wd
    var tid = thread_idx.x
    var y = block_idx.y
    var x = block_idx.x * BLOCK + tid
    var active = x < wd
    var wy = W4(0)
    var offy = I4(0)
    _row_weights[kind](y, p, wy, offy)
    var i = 0
    var t: Float32 = 0.0
    _x_interval(x, p, i, t)
    var total: Float32 = 0.0
    var table = stack_allocation[
        GPU_TABLE, Float32, address_space=AddressSpace.SHARED
    ]()
    # the table entry this thread fills (2 * n_int <= BLOCK, see
    # MAX_GPU_INTERVALS): shift component c, x knot interval ii
    var fills = tid < 2 * n_int
    var c = 1 if tid >= n_int else 0
    var ii = tid - c * n_int
    var field_size = nh * nw
    var shifts_c = shifts.unsafe_offset(c * field_size)
    var img = frames
    var dst_px = dst.unsafe_offset(y * wd + x)
    var fy = Float32(y)
    var fx = Float32(x)
    var h32 = Int32(h)
    var w32 = Int32(wd)
    for f in range(T):
        # double-buffered: a thread still evaluating frame f - 1 reads the
        # other half, and nobody writes this half again before the barrier
        # of frame f + 1, which every thread reaches only after frame f
        var half = (f & 1) * (2 * MAX_GPU_INTERVALS * 4)
        if fills:
            var poly = _row_polynomial[kind](shifts_c, 0, ii, nw, wy, offy)
            comptime for m in range(4):
                table[unsafe_offset=half + 4 * tid + m] = poly[m]
        shifts_c = shifts_c.unsafe_offset(2 * field_size)
        barrier()
        if active:
            var oy = half + 4 * i
            var ox = oy + 4 * n_int
            var sy = (
                (table[unsafe_offset=oy + 3] * t + table[unsafe_offset=oy + 2])
                * t
                + table[unsafe_offset=oy + 1]
            ) * t + table[unsafe_offset=oy]
            var sx = (
                (table[unsafe_offset=ox + 3] * t + table[unsafe_offset=ox + 2])
                * t
                + table[unsafe_offset=ox + 1]
            ) * t + table[unsafe_offset=ox]
            var v = _sample_scalar[interp](img, h32, w32, fy + sy, fx + sx)
            comptime if write:
                dst_px[] = v
                dst_px = dst_px.unsafe_offset(plane)
            comptime if sum:
                total += v
        img = img.unsafe_offset(plane)
    comptime if sum:
        if active:
            acc[unsafe_offset=y * wd + x] = total
