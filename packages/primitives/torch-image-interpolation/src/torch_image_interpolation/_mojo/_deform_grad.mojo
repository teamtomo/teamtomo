"""Gradients of `apply_deformation_field` (the adjoint of `_deform.mojo`).

With `g` the gradient of the loss at output pixel `(f, y, x)` (the cotangent of
the corrected frames, plus that of their sum) and `(cy, cx)` the position it
sampled:

- the frames receive `g` times the sampling weight of each tap
  (if GRAD_FRAMES);
- the shift there receives `u = (g dv/dcy, g dv/dcx)`, with `dv/dc` the
  analytical derivative of the interpolant. The control points receive `u` times
  their spline weights (if GRAD_SHIFTS).

The field is evaluated as in the forward pass, again without being stored, and
nothing is saved per pixel between the passes.

The spline weights are separable and a row's pixels share the y weights, so a
row's `u` is only reduced over x here, to one value per control point column:

    grad_rows  (T, 2, H, nw)

The caller contracts the rows with the `(H, nh)` y weights
(`_ops.apply_deformation_field_backward`). Rows write disjoint parts of
`grad_rows`, so the CPU needs no synchronisation for it.

Layouts are those of `_deform.mojo`; `grad_out (T, H, W)` and `grad_acc (H, W)`
are the cotangents, each read only if its flag in `DeformParams` is set, and
`grad_frames (T, H, W)` and `grad_rows` are accumulated into (zeroed by the
caller).
"""

from max.gpu import WARP_SIZE, barrier, block_idx, lane_id, thread_idx
from max.gpu.primitives.warp import sum as warp_sum
from std.math import floor
from std.memory import AddressSpace, stack_allocation

from teamtomo_spline import (
    F32Ptr,
    I4,
    W4,
    axis_weights,
    fold_taps_adjoint,
    interval_polynomial_adjoint,
)

from _common import BLOCK, LINEAR, _add
from _deform import (
    DeformParams,
    GPU_TABLE,
    I32Ptr,
    KEYS_1,
    KEYS_2,
    KEYS_3,
    MAX_GPU_INTERVALS,
    VW,
    _cubic_taps,
    _horner,
    _row_polynomial,
    _row_weights,
    _x_interval,
)


@always_inline
def _cubic_taps_derivative[
    w: Int
](t: SIMD[DType.float32, w]) -> Array[SIMD[DType.float32, w], 4]:
    """`d _cubic_taps(t) / dt`."""
    var out = Array[SIMD[DType.float32, w], 4](fill=SIMD[DType.float32, w](0))
    comptime for k in range(4):
        out[k] = (3.0 * KEYS_3[k] * t + 2.0 * KEYS_2[k]) * t + KEYS_1[k]
    return out^


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


@always_inline
def _row_table[
    kind: Int
](f: Int, shifts: F32Ptr, wy: W4, offy: I4, table: F32Ptr, p: DeformParams):
    """The cubics of both shift components of frame `f` on a row (see `_deform`).
    """
    var nw = Int(p.nw)
    var field_size = Int(p.nh) * nw
    var n_int = p.intervals()
    for c in range(2):
        for i in range(n_int):
            table.unsafe_store(
                4 * (c * n_int + i),
                _row_polynomial[kind](
                    shifts, (f * 2 + c) * field_size, i, nw, wy, offy
                ),
            )


@always_inline
def _shifts_at[
    w: Int
](x: Int, x_interval: I32Ptr, x_t: F32Ptr, table: F32Ptr, n_int: Int) -> Tuple[
    SIMD[DType.float32, w], SIMD[DType.float32, w]
]:
    """`(sy, sx)` of pixels `x ..< x + w` from a row's table."""
    var it = x_interval.unsafe_load[width=w](x)
    var t = x_t.unsafe_load[width=w](x)
    var first = Int(it[0])
    if Int(it[w - 1]) == first:
        return (
            _horner[w](table.unsafe_load[width=4](4 * first), t),
            _horner[w](table.unsafe_load[width=4](4 * (n_int + first)), t),
        )
    var sy = SIMD[DType.float32, w](0)
    var sx = SIMD[DType.float32, w](0)
    comptime for lane in range(w):
        var i = Int(it[lane])
        sy[lane] = _horner[1](table.unsafe_load[width=4](4 * i), t[lane])
        sx[lane] = _horner[1](
            table.unsafe_load[width=4](4 * (n_int + i)), t[lane]
        )
    return (sy, sx)


def row_tap_range[
    kind: Int
](
    f: Int,
    y: Int,
    shifts: F32Ptr,
    x_interval: I32Ptr,
    x_t: F32Ptr,
    table: F32Ptr,
    p: DeformParams,
    mut lo: Int,
    mut hi: Int,
):
    """Widen `[lo, hi)` to the frame rows that the taps of row `y` can touch."""
    var h = Int(p.h)
    var wd = Int(p.w)
    var n_int = p.intervals()
    var wy = W4(0)
    var offy = I4(0)
    _row_weights[kind](y, p, wy, offy)
    _row_table[kind](f, shifts, wy, offy, table, p)
    # positions off the frame touch nothing: they are clamped to it, so that
    # they can at worst widen the range to the frame's edge
    var top = Float32(h - 1)
    var least = top
    var most: Float32 = 0.0
    var x = 0
    while x + VW <= wd:
        var cy = _shifts_at[VW](x, x_interval, x_t, table, n_int)[0] + Float32(
            y
        )
        cy = max(min(cy, top), 0.0)
        least = min(least, cy.reduce_min())
        most = max(most, cy.reduce_max())
        x += VW
    while x < wd:
        var cy = _shifts_at[1](x, x_interval, x_t, table, n_int)[0] + Float32(y)
        cy = max(min(cy, top), 0.0)
        least = min(least, cy)
        most = max(most, cy)
        x += 1
    lo = min(lo, max(Int(floor(least)) - 1, 0))
    hi = max(hi, min(Int(floor(most)) + 3, h))


@always_inline
def _scatter_pixel[
    interp: Int
](dst: F32Ptr, row0: Int, h: Int, wd: Int, iy: Int, ix: Int, wy: W4, wx: W4,):
    """`dst[tap] += wy wx` at the taps around `(iy, ix)`, clamped to the frame.

    `dst` starts at row `row0` of the frame. Linear sampling uses the first two
    weights, of taps `iy`, `iy + 1`.
    """
    comptime taps = 2 if interp == LINEAR else 4
    comptime before = 0 if interp == LINEAR else 1
    var x0 = ix - before
    var interior = x0 >= 0 and x0 + taps <= wd
    comptime for j in range(taps):
        var r = (min(max(iy - before + j, 0), h - 1) - row0) * wd
        if interior:
            var at = r + x0
            comptime if taps == 4:
                dst.unsafe_store(at, dst.unsafe_load[width=4](at) + wy[j] * wx)
            else:
                dst[unsafe_offset=at] += wy[j] * wx[0]
                dst[unsafe_offset=at + 1] += wy[j] * wx[1]
        else:
            comptime for k in range(taps):
                var col = min(max(x0 + k, 0), wd - 1)
                dst[unsafe_offset=r + col] += wy[j] * wx[k]


@always_inline
def _pixels_backward[
    interp: Int, grad_frames: Bool, grad_shifts: Bool, w: Int
](
    x: Int,
    fy: Float32,
    img: F32Ptr,
    g_out: F32Ptr,
    g_acc: F32Ptr,
    dst: F32Ptr,
    row0: Int,
    x_interval: I32Ptr,
    x_t: F32Ptr,
    table: F32Ptr,
    moments: F32Ptr,
    p: DeformParams,
):
    """Adjoint of `_deform._pixels` for pixels `x ..< x + w` of a row.

    `g_out`, `g_acc` start at the row; `dst` at row `row0` of the frame's
    gradient. `moments` accumulates, per shift component and x knot interval,
    the gradient with respect to the 4 coefficients of its cubic: the sums of
    `u t^m`.
    """
    comptime FV = SIMD[DType.float32, w]
    comptime IV = SIMD[DType.int32, w]
    var h = Int(p.h)
    var wd = Int(p.w)
    var n_int = p.intervals()
    var g = FV(0)
    if p.has_grad_out != 0:
        g += g_out.unsafe_load[width=w](x)
    if p.has_grad_acc != 0:
        g += g_acc.unsafe_load[width=w](x)
    var s = _shifts_at[w](x, x_interval, x_t, table, n_int)
    var cx = FV(Float32(x))
    comptime for lane in range(w):
        cx[lane] += Float32(lane)
    cx += s[1]
    var cy = s[0] + fy
    var inside = (
        cy.ge(0.0) & cy.le(Float32(h - 1)) & cx.ge(0.0) & cx.le(Float32(wd - 1))
    )
    # lanes outside stay finite, gather a valid tap and get a zero gradient
    cy = inside.select(cy, FV(0))
    cx = inside.select(cx, FV(0))
    g = inside.select(g, FV(0))
    var y_floor = floor(cy)
    var x_floor = floor(cx)
    var ty = cy - y_floor
    var tx = cx - x_floor
    var iy = y_floor.cast[DType.int32]()
    var ix = x_floor.cast[DType.int32]()
    var hi_y = IV(h - 1)
    var hi_x = IV(wd - 1)

    comptime taps = 2 if interp == LINEAR else 4
    var wy = Array[FV, 4](fill=FV(0))
    var wx = Array[FV, 4](fill=FV(0))
    comptime if interp == LINEAR:
        wy[0] = 1.0 - ty
        wy[1] = ty
        wx[0] = 1.0 - tx
        wx[1] = tx
    else:
        wy = _cubic_taps[w](ty)
        wx = _cubic_taps[w](tx)

    comptime if grad_shifts:
        comptime before = 0 if interp == LINEAR else 1
        var dwy = Array[FV, 4](fill=FV(0))
        var dwx = Array[FV, 4](fill=FV(0))
        comptime if interp == LINEAR:
            dwy[0] = FV(-1)
            dwy[1] = FV(1)
            dwx[0] = FV(-1)
            dwx[1] = FV(1)
        else:
            dwy = _cubic_taps_derivative[w](ty)
            dwx = _cubic_taps_derivative[w](tx)
        var cols = Array[IV, 4](fill=IV(0))
        comptime for k in range(taps):
            cols[k] = min(max(ix + Int32(k - before), 0), hi_x)
        var uy = FV(0)
        var ux = FV(0)
        comptime for j in range(taps):
            var r = min(max(iy + Int32(j - before), 0), hi_y) * Int32(wd)
            var row = FV(0)
            var drow = FV(0)
            comptime for k in range(taps):
                var v = img.unsafe_gather(r + cols[k])
                row += wx[k] * v
                drow += dwx[k] * v
            uy += dwy[j] * row
            ux += wy[j] * drow
        # masked again: 0 * a non-finite pixel is NaN, not a zero gradient
        uy = inside.select(uy * g, FV(0))
        ux = inside.select(ux * g, FV(0))
        var it = x_interval.unsafe_load[width=w](x)
        var t = x_t.unsafe_load[width=w](x)
        var first = Int(it[0])
        if Int(it[w - 1]) == first:
            var my = W4(0)
            var mx = W4(0)
            comptime for m in range(4):
                my[m] = uy.reduce_add()
                mx[m] = ux.reduce_add()
                uy *= t
                ux *= t
            var ay = 4 * first
            var ax = 4 * (n_int + first)
            moments.unsafe_store(ay, moments.unsafe_load[width=4](ay) + my)
            moments.unsafe_store(ax, moments.unsafe_load[width=4](ax) + mx)
        else:
            comptime for lane in range(w):
                var tl = t[lane]
                var powers = W4(1.0, tl, tl * tl, tl * tl * tl)
                var ay = 4 * Int(it[lane])
                var ax = ay + 4 * n_int
                moments.unsafe_store(
                    ay, moments.unsafe_load[width=4](ay) + uy[lane] * powers
                )
                moments.unsafe_store(
                    ax, moments.unsafe_load[width=4](ax) + ux[lane] * powers
                )

    comptime if grad_frames:
        comptime for lane in range(w):
            if inside[lane]:
                var ly = W4(0)
                var lx = W4(0)
                comptime for k in range(taps):
                    ly[k] = wy[k][lane] * g[lane]
                    lx[k] = wx[k][lane]
                _scatter_pixel[interp](
                    dst, row0, h, wd, Int(iy[lane]), Int(ix[lane]), ly, lx
                )


@always_inline
def deform_backward_row_cpu[
    kind: Int, interp: Int, grad_frames: Bool, grad_shifts: Bool
](
    f: Int,
    y: Int,
    frames: F32Ptr,
    shifts: F32Ptr,
    grad_out: F32Ptr,
    grad_acc: F32Ptr,
    dst: F32Ptr,
    row0: Int,
    grad_rows: F32Ptr,
    x_interval: I32Ptr,
    x_t: F32Ptr,
    table: F32Ptr,
    p: DeformParams,
):
    """Adjoint of row `y` of frame `f`.

    `dst` is the frame's gradient from row `row0` on: the caller guarantees
    that it covers the rows sampled and that nobody else writes to it.
    `table` has room for `4 * 4 * p.intervals()` floats: the row's cubics, then
    their gradient.
    """
    var h = Int(p.h)
    var wd = Int(p.w)
    var nw = Int(p.nw)
    var n_int = p.intervals()
    var wy = W4(0)
    var offy = I4(0)
    _row_weights[kind](y, p, wy, offy)
    _row_table[kind](f, shifts, wy, offy, table, p)
    var moments = table.unsafe_offset(8 * n_int)
    comptime if grad_shifts:
        for i in range(8 * n_int):
            moments[unsafe_offset=i] = 0.0
    var plane = h * wd
    var fy = Float32(y)
    var img = frames.unsafe_offset(f * plane)
    var g_out = grad_out.unsafe_offset(f * plane + y * wd)
    var g_acc = grad_acc.unsafe_offset(y * wd)
    var x = 0
    while x + VW <= wd:
        _pixels_backward[interp, grad_frames, grad_shifts, VW](
            x,
            fy,
            img,
            g_out,
            g_acc,
            dst,
            row0,
            x_interval,
            x_t,
            table,
            moments,
            p,
        )
        x += VW
    while x < wd:
        _pixels_backward[interp, grad_frames, grad_shifts, 1](
            x,
            fy,
            img,
            g_out,
            g_acc,
            dst,
            row0,
            x_interval,
            x_t,
            table,
            moments,
            p,
        )
        x += 1
    comptime if grad_shifts:
        for c in range(2):
            var row = ((f * 2 + c) * h + y) * nw
            for i in range(n_int):
                var m = moments.unsafe_load[width=4](4 * (c * n_int + i))
                if nw == 1:  # constant in x
                    grad_rows[unsafe_offset=row] += m[0]
                    continue
                var v = fold_taps_adjoint(
                    interval_polynomial_adjoint[kind](m), i, nw
                )
                comptime for k in range(4):
                    var col = min(max(i - 1 + k, 0), nw - 1)
                    grad_rows[unsafe_offset=row + col] += v[k]


# ---------------------------------------------------------------------------
# GPU: the forward pass' grid, a block is part of one row
# ---------------------------------------------------------------------------

# The reduction of a block's `u` to control point columns (Metal has no
# threadgroup float atomics): per (shift component, spline tap), each subgroup
# sums its pixels, and one thread the subgroups' sums, in threadgroup memory.
comptime SUMS = 2 * 4  # (component, tap) pairs
comptime GROUPS = BLOCK // WARP_SIZE


def deform_backward_kernel[
    kind: Int, interp: Int, grad_frames: Bool, grad_shifts: Bool
](
    frames: F32Ptr,
    shifts: F32Ptr,
    grad_out: F32Ptr,
    grad_acc: F32Ptr,
    dst: F32Ptr,
    grad_rows: F32Ptr,
    p: DeformParams,
):
    """Adjoint of `_deform.deform_kernel`, launched on the same grid.

    Threads of different blocks meet in the frames' gradient (neighbouring
    samples) and in a row of `grad_rows`: both are accumulated atomically.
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
    var x0 = block_idx.x * BLOCK
    var x = x0 + tid
    var active = x < wd
    var n_active = min(wd - x0, BLOCK)
    var wy = W4(0)
    var offy = I4(0)
    _row_weights[kind](y, p, wy, offy)
    var i = 0
    var t: Float32 = 0.0
    _x_interval(x, p, i, t)
    var table = stack_allocation[
        GPU_TABLE, Float32, address_space=AddressSpace.SHARED
    ]()
    var fills = tid < 2 * n_int
    var c = 1 if tid >= n_int else 0
    var ii = tid - c * n_int
    var field_size = nh * nw
    var shifts_c = shifts.unsafe_offset(c * field_size)

    var partial = stack_allocation[
        (2 * SUMS * GROUPS) if grad_shifts else 1,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    # spline weights of the pixel's 4 taps in x, the same in every frame
    var wt = W4(0)
    # knot intervals the block's pixels lie in
    var i_first = 0
    var i_last = 0
    comptime if grad_shifts:
        var unused: Float32 = 0.0
        _x_interval(x0, p, i_first, unused)
        _x_interval(x0 + n_active - 1, p, i_last, unused)
        var unused_offsets = I4(0)
        axis_weights[kind](
            Float32(x) / Float32(max(wd - 1, 1)), nw, 1, wt, unused_offsets
        )

    var h32 = Int32(h)
    var w32 = Int32(wd)
    var fy = Float32(y)
    var fx = Float32(x)
    var pixel = y * wd + x
    var g_sum: Float32 = 0.0
    if active and p.has_grad_acc != 0:
        g_sum = grad_acc[unsafe_offset=pixel]

    for f in range(T):
        # double-buffered, as in the forward pass
        var half = (f & 1) * (2 * MAX_GPU_INTERVALS * 4)
        if fills:
            var poly = _row_polynomial[kind](shifts_c, 0, ii, nw, wy, offy)
            comptime for m in range(4):
                table[unsafe_offset=half + 4 * tid + m] = poly[m]
        shifts_c = shifts_c.unsafe_offset(2 * field_size)
        barrier()
        var uy: Float32 = 0.0
        var ux: Float32 = 0.0
        if active:
            var oy = half + 4 * i
            var ox = oy + 4 * n_int
            var py = W4(0)
            var px = W4(0)
            comptime for m in range(4):
                py[m] = table[unsafe_offset=oy + m]
                px[m] = table[unsafe_offset=ox + m]
            var cy = fy + _horner[1](py, t)
            var cx = fx + _horner[1](px, t)
            if (
                cy >= 0.0
                and cy <= Float32(h32 - 1)
                and cx >= 0.0
                and cx <= Float32(w32 - 1)
            ):
                var g = g_sum
                if p.has_grad_out != 0:
                    g += grad_out[unsafe_offset=f * plane + pixel]
                _pixel_backward_gpu[interp, grad_frames, grad_shifts](
                    frames.unsafe_offset(f * plane),
                    dst.unsafe_offset(f * plane if grad_frames else 0),
                    h32,
                    w32,
                    cy,
                    cx,
                    g,
                    uy,
                    ux,
                )
        comptime if grad_shifts:
            # one round per knot interval in the block (nearly always one);
            # double-buffered like the table, so that one barrier per round
            # suffices
            for interval in range(i_first, i_last + 1):
                var buffer = (interval & 1) * (SUMS * GROUPS)
                var here = i == interval
                var gy = wt * (uy if here else 0.0)
                var gx = wt * (ux if here else 0.0)
                var slot = buffer + (tid // WARP_SIZE) * SUMS
                comptime for k in range(4):
                    var sum_y = warp_sum(gy[k])
                    var sum_x = warp_sum(gx[k])
                    if lane_id() == 0:
                        partial[unsafe_offset=slot + 2 * k] = sum_y
                        partial[unsafe_offset=slot + 2 * k + 1] = sum_x
                barrier()
                if tid < SUMS:
                    var total: Float32 = 0.0
                    comptime for q in range(GROUPS):
                        total += partial[unsafe_offset=buffer + q * SUMS + tid]
                    var col = min(max(interval - 1 + (tid >> 1), 0), nw - 1)
                    var row = ((f * 2 + (tid & 1)) * h + y) * nw
                    _add[True](grad_rows, row + col, total)


@always_inline
def _pixel_backward_gpu[
    interp: Int, grad_frames: Bool, grad_shifts: Bool
](
    img: F32Ptr,
    dst: F32Ptr,
    h: Int32,
    wd: Int32,
    cy: Float32,
    cx: Float32,
    g: Float32,
    mut uy: Float32,
    mut ux: Float32,
):
    """Adjoint of `_deform._sample_scalar` at a position inside the frame.

    Adds to the frame's gradient `dst`; sets `(uy, ux)`, the gradient with
    respect to `(cy, cx)`. 32-bit index arithmetic, as there.
    """
    comptime I32x4 = SIMD[DType.int32, 4]
    comptime taps = 2 if interp == LINEAR else 4
    comptime OFFSETS = I32x4(0, 1, 1, 1) if interp == LINEAR else I32x4(
        -1, 0, 1, 2
    )
    var y_floor = floor(cy)
    var x_floor = floor(cx)
    var ty = cy - y_floor
    var tx = cx - x_floor
    var cols = min(max(I32x4(Int32(x_floor)) + OFFSETS, 0), wd - 1)
    var rows = min(max(I32x4(Int32(y_floor)) + OFFSETS, 0), h - 1) * wd
    var wy = W4(1.0 - ty, ty, 0.0, 0.0)
    var wx = W4(1.0 - tx, tx, 0.0, 0.0)
    var dwy = W4(-1.0, 1.0, 0.0, 0.0)
    var dwx = W4(-1.0, 1.0, 0.0, 0.0)
    comptime if interp != LINEAR:
        wy = ((KEYS_3 * ty + KEYS_2) * ty + KEYS_1) * ty
        wy[1] += 1.0  # KEYS_0
        wx = ((KEYS_3 * tx + KEYS_2) * tx + KEYS_1) * tx
        wx[1] += 1.0
        dwy = (KEYS_3 * (3.0 * ty) + KEYS_2 * 2.0) * ty + KEYS_1
        dwx = (KEYS_3 * (3.0 * tx) + KEYS_2 * 2.0) * tx + KEYS_1
    comptime if grad_shifts:
        var dy: Float32 = 0.0
        var dx: Float32 = 0.0
        comptime for j in range(taps):
            var row: Float32 = 0.0
            var drow: Float32 = 0.0
            comptime for k in range(taps):
                var v = img[unsafe_offset=Int(rows[j] + cols[k])]
                row += wx[k] * v
                drow += dwx[k] * v
            dy += dwy[j] * row
            dx += wy[j] * drow
        uy = g * dy
        ux = g * dx
    comptime if grad_frames:
        comptime for j in range(taps):
            var gj = g * wy[j]
            comptime for k in range(taps):
                _add[True](dst, Int(rows[j] + cols[k]), gj * wx[k])
