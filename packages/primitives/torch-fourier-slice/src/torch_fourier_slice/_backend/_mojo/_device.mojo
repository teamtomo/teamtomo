"""GPU plumbing: the per-pixel kernels and their launchers.

Each kernel runs one thread per rfft output pixel. `SliceParams` / `LineParams`
aren't `DevicePassable` (`Int` isn't a fixed-width kernel-argument type), so
each launcher packs them into one `DeviceSliceParams` / `DeviceLineParams` (see
`_common.mojo`) and every kernel takes that as its single params argument,
unpacking it back on entry -- the per-pixel math is shared with the CPU
path unchanged. The kernels read and write torch device memory in place --
the Python caller passes raw device addresses (see `fourier_slice_gpu.mojo`
/ `_backend/_device.py`), so there is no host<->device staging here.
"""

from max.gpu import (
    block_dim,
    block_idx,
    global_idx,
    thread_idx,
)
from std.math import ceildiv
from std.memory import OpaquePointer

from layout import TileTensor, row_major

from max.gpu.host import DeviceContext

from _common import (
    BLOCK,
    CUBIC,
    _rfft_half,
    SCATTER_BLOCK,
    SCATTER_COARSEN_LINEAR,
    _grad_add,
    _line_2d_pose_grad_offsets,
    _line_3d_pose_grad_offsets,
    _slice_3d_pose_grad_offsets,
    _scatter_coarsen,
    _warp_pose_uniform,
    InsertSlice3DPoseGradBuffers,
    InsertLine2DPoseGradBuffers,
    InsertLine3DPoseGradBuffers,
    DeviceLineParams,
    DeviceSliceParams,
    DeviceDivisors,
    Float32Ptr,
    ExtractSlice3DPoseGradBuffers,
    ExtractLine2DPoseGradBuffers,
    ExtractLine3DPoseGradBuffers,
    LineParams,
    SliceParams,
    ExtractSlice3DBuffers,
    ExtractLine2DBuffers,
    ExtractLine3DBuffers,
    InsertSlice3DBuffers,
    InsertLine2DBuffers,
    InsertLine3DBuffers,
    InsertSlice3DWeightGradBuffers,
    InsertLine2DWeightGradBuffers,
    InsertLine3DWeightGradBuffers,
)
from _line_3d import (
    _extract_line_3d_pixel,
    _insert_line_3d_pixel,
    _insert_line_3d_sample,
)
from _line_2d import (
    _extract_line_2d_pixel,
    _insert_line_2d_pixel,
    _insert_line_2d_sample,
)
from _line_2d_grad import (
    _insert_line_2d_pose_grad_pixel,
    _extract_line_2d_pose_grad_pixel,
    _insert_line_2d_weight_grad_pixel,
)
from _line_3d_grad import (
    _insert_line_3d_pose_grad_pixel,
    _extract_line_3d_pose_grad_pixel,
    _insert_line_3d_weight_grad_pixel,
)
from _scatter_gpu import _splat_2d_separable, _splat_3d_separable
from _slice_3d import (
    _extract_slice_3d_pixel,
    _insert_slice_3d_pixel,
    _insert_slice_3d_sample,
)
from _slice_3d_grad import (
    MAG_GRAD_WIDTH,
    POSE_GRAD_LANES,
    _insert_slice_3d_pose_grad_pixel,
    _extract_slice_3d_pose_grad_pixel,
    _insert_slice_3d_weight_grad_pixel,
)


# Cumulative optimisation levels of the insertion kernels, selected at run time
# (`KernelParams.gpu_opt`, from the private `TORCH_FOURIER_SLICE_GPU_OPT`) so
# that benchmarks compare them in one process. Level 0 is the original code.
comptime OPT_FAST_DIV = 1  # split the flat index with `DeviceDivisors`
comptime OPT_TILED = 2  # slices: a block takes a 2D tile of one slice
comptime OPT_SEPARABLE = 3  # linear: separable stored addresses (`_scatter_gpu.mojo`)
comptime GPU_OPT_LEVELS = 4  # levels 0 .. GPU_OPT_LEVELS - 1

# Slice tile width (pixels along x) from `OPT_TILED`; its height fills the block.
# Narrow tiles keep the atomics of a warp in a compact patch of the volume.
comptime SLICE_TILE_W = 8
comptime SLICE_TILE_BLOCK = 256


# ---------------------------------------------------------------------------
# Kernels (one thread per rfft pixel; unpack `dp` back to `p` on entry)
# ---------------------------------------------------------------------------


def _extract_slice_3d_gpu_kernel[
    interp: Int
](
    rec: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    proj: Float32Ptr,
    dp: DeviceSliceParams,
):
    var idx = global_idx.x
    if idx >= Int(dp.total):
        return
    var p = dp.to_params(interp)
    var psh = p.proj_sidelength_half()
    var x = idx % psh
    var t = idx // psh
    var y = t % p.proj_sidelength
    var vp = t // p.proj_sidelength
    _extract_slice_3d_pixel[interp](
        rec, rot, shifts_2d, shifts_3d, proj, vp // p.bp, vp % p.bp, y, x, p
    )


def _insert_slice_3d_gpu_kernel[
    interp: Int, coarsen: Int, opt: Int
](
    inp: Float32Ptr,
    weights: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    vol: Float32Ptr,
    wvol: Float32Ptr,
    dp: DeviceSliceParams,
    divs: DeviceDivisors,
):
    # Atomic-scatter kernel. Below `OPT_TILED` each thread handles `coarsen`
    # consecutive-in-warp pixels (block_base + k*block_dim + tid) of the flat
    # pixel index, so the `SliceParams` setup is amortised and the unrolled
    # `comptime for` exposes ILP across independent atomic adds. From
    # `OPT_TILED` a block takes one `SLICE_TILE_W` x `SLICE_TILE_H` tile of
    # one slice instead (`divs` = tiles per row, tiles per slice, bp).
    var p = dp.to_params(interp)
    comptime if opt >= OPT_TILED:
        comptime TH = SLICE_TILE_BLOCK // SLICE_TILE_W
        var vp, tile = divs.divmod1(UInt32(block_idx.x))
        var ty, tx = divs.divmod0(tile)
        var bv, bp = divs.divmod2(vp)
        var x = Int(tx) * SLICE_TILE_W + thread_idx.x % SLICE_TILE_W
        var y = Int(ty) * TH + thread_idx.x // SLICE_TILE_W
        if x < p.proj_sidelength_half() and y < p.proj_sidelength:
            _insert_slice_3d_pixel_at[interp, opt](
                inp,
                weights,
                rot,
                shifts_2d,
                shifts_3d,
                vol,
                wvol,
                Int(bv),
                Int(bp),
                y,
                x,
                p,
            )
        return
    var total = Int(dp.total)
    var psh = p.proj_sidelength_half()
    var block_base = block_idx.x * block_dim.x * coarsen
    var tid = thread_idx.x

    comptime for k in range(coarsen):
        var idx = block_base + k * block_dim.x + tid
        if idx < total:
            var i_bv: Int
            var i_bp: Int
            var y: Int
            var x: Int
            comptime if opt >= OPT_FAST_DIV:
                var t, xx = divs.divmod0(UInt32(idx))
                var vp, yy = divs.divmod1(t)
                var bv, bp = divs.divmod2(vp)
                i_bv = Int(bv)
                i_bp = Int(bp)
                y = Int(yy)
                x = Int(xx)
            else:
                x = idx % psh
                var t = idx // psh
                y = t % p.proj_sidelength
                var vp = t // p.proj_sidelength
                i_bv = vp // p.bp
                i_bp = vp % p.bp
            _insert_slice_3d_pixel_at[interp, opt](
                inp,
                weights,
                rot,
                shifts_2d,
                shifts_3d,
                vol,
                wvol,
                i_bv,
                i_bp,
                y,
                x,
                p,
            )


@always_inline
def _insert_slice_3d_pixel_at[
    interp: Int, opt: Int
](
    inp: Float32Ptr,
    weights: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    vol: Float32Ptr,
    wvol: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    y: Int,
    x: Int,
    p: SliceParams,
):
    """`_insert_slice_3d_pixel`, with separable addresses from `OPT_SEPARABLE`.
    """
    comptime if opt >= OPT_SEPARABLE and interp != CUBIC:
        var s = _insert_slice_3d_sample(
            inp, weights, rot, shifts_2d, shifts_3d, i_bv, i_bp, y, x, p
        )
        if s.valid:
            var cells = p.sidelength * p.sidelength * _rfft_half(p.sidelength)
            _splat_3d_separable[interp](
                vol.unsafe_offset(i_bv * cells * 2),
                wvol.unsafe_offset(i_bv * cells),
                p.sidelength,
                p.scatter_flags(),
                s,
            )
    else:
        _insert_slice_3d_pixel[interp](
            inp,
            weights,
            rot,
            shifts_2d,
            shifts_3d,
            vol,
            wvol,
            i_bv,
            i_bp,
            y,
            x,
            p,
        )


def _extract_line_3d_gpu_kernel[
    interp: Int
](
    rec: Float32Ptr,
    direction: Float32Ptr,
    shifts_3d: Float32Ptr,
    line: Float32Ptr,
    dp: DeviceLineParams,
):
    var idx = global_idx.x
    if idx >= Int(dp.total):
        return
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx % lsh
    var vp = idx // lsh
    _extract_line_3d_pixel[interp](
        rec, direction, shifts_3d, line, vp // p.bp, vp % p.bp, x, p
    )


def _insert_line_3d_gpu_kernel[
    interp: Int, coarsen: Int, opt: Int
](
    inp: Float32Ptr,
    weights: Float32Ptr,
    direction: Float32Ptr,
    shifts_3d: Float32Ptr,
    vol: Float32Ptr,
    wvol: Float32Ptr,
    dp: DeviceLineParams,
    divs: DeviceDivisors,
):
    var p = dp.to_params(interp)
    var total = Int(dp.total)
    var lsh = p.proj_sidelength_half()
    var block_base = block_idx.x * block_dim.x * coarsen
    var tid = thread_idx.x

    comptime for k in range(coarsen):
        var idx = block_base + k * block_dim.x + tid
        if idx < total:
            var i_bv: Int
            var i_bp: Int
            var x: Int
            comptime if opt >= OPT_FAST_DIV:
                var vp, xx = divs.divmod0(UInt32(idx))
                var bv, bp = divs.divmod1(vp)
                i_bv = Int(bv)
                i_bp = Int(bp)
                x = Int(xx)
            else:
                x = idx % lsh
                var vp = idx // lsh
                i_bv = vp // p.bp
                i_bp = vp % p.bp
            _insert_line_3d_pixel_at[interp, opt](
                inp,
                weights,
                direction,
                shifts_3d,
                vol,
                wvol,
                i_bv,
                i_bp,
                x,
                p,
            )


@always_inline
def _insert_line_3d_pixel_at[
    interp: Int, opt: Int
](
    inp: Float32Ptr,
    weights: Float32Ptr,
    direction: Float32Ptr,
    shifts_3d: Float32Ptr,
    vol: Float32Ptr,
    wvol: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    x: Int,
    p: LineParams,
):
    """`_insert_line_3d_pixel`, with separable addresses from `OPT_SEPARABLE`."""
    comptime if opt >= OPT_SEPARABLE and interp != CUBIC:
        var s = _insert_line_3d_sample(
            inp, weights, direction, shifts_3d, i_bv, i_bp, x, p
        )
        if s.valid:
            var cells = p.sidelength * p.sidelength * _rfft_half(p.sidelength)
            _splat_3d_separable[interp](
                vol.unsafe_offset(i_bv * cells * 2),
                wvol.unsafe_offset(i_bv * cells),
                p.sidelength,
                p.scatter_flags(),
                s,
            )
    else:
        _insert_line_3d_pixel[interp](
            inp, weights, direction, shifts_3d, vol, wvol, i_bv, i_bp, x, p
        )


def _extract_line_2d_gpu_kernel[
    interp: Int
](
    img: Float32Ptr,
    direction: Float32Ptr,
    shifts_2d: Float32Ptr,
    line: Float32Ptr,
    dp: DeviceLineParams,
):
    var idx = global_idx.x
    if idx >= Int(dp.total):
        return
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx % lsh
    var vp = idx // lsh
    _extract_line_2d_pixel[interp](
        img, direction, shifts_2d, line, vp // p.bp, vp % p.bp, x, p
    )


def _insert_line_2d_gpu_kernel[
    interp: Int, coarsen: Int, opt: Int
](
    inp: Float32Ptr,
    weights: Float32Ptr,
    direction: Float32Ptr,
    shifts_2d: Float32Ptr,
    vol: Float32Ptr,
    wvol: Float32Ptr,
    dp: DeviceLineParams,
    divs: DeviceDivisors,
):
    var p = dp.to_params(interp)
    var total = Int(dp.total)
    var lsh = p.proj_sidelength_half()
    var block_base = block_idx.x * block_dim.x * coarsen
    var tid = thread_idx.x

    comptime for k in range(coarsen):
        var idx = block_base + k * block_dim.x + tid
        if idx < total:
            var i_bv: Int
            var i_bp: Int
            var x: Int
            comptime if opt >= OPT_FAST_DIV:
                var vp, xx = divs.divmod0(UInt32(idx))
                var bv, bp = divs.divmod1(vp)
                i_bv = Int(bv)
                i_bp = Int(bp)
                x = Int(xx)
            else:
                x = idx % lsh
                var vp = idx // lsh
                i_bv = vp // p.bp
                i_bp = vp % p.bp
            _insert_line_2d_pixel_at[interp, opt](
                inp,
                weights,
                direction,
                shifts_2d,
                vol,
                wvol,
                i_bv,
                i_bp,
                x,
                p,
            )


@always_inline
def _insert_line_2d_pixel_at[
    interp: Int, opt: Int
](
    inp: Float32Ptr,
    weights: Float32Ptr,
    direction: Float32Ptr,
    shifts_2d: Float32Ptr,
    vol: Float32Ptr,
    wvol: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    x: Int,
    p: LineParams,
):
    """`_insert_line_2d_pixel`, with separable addresses from `OPT_SEPARABLE`."""
    comptime if opt >= OPT_SEPARABLE and interp != CUBIC:
        var s = _insert_line_2d_sample(
            inp, weights, direction, shifts_2d, i_bv, i_bp, x, p
        )
        if s.valid:
            var cells = p.sidelength * _rfft_half(p.sidelength)
            _splat_2d_separable[interp](
                vol.unsafe_offset(i_bv * cells * 2),
                wvol.unsafe_offset(i_bv * cells),
                p.sidelength,
                p.scatter_flags(),
                s,
            )
    else:
        _insert_line_2d_pixel[interp](
            inp, weights, direction, shifts_2d, vol, wvol, i_bv, i_bp, x, p
        )


def _extract_line_2d_pose_grad_kernel[
    interp: Int
](
    img: Float32Ptr,
    direction: Float32Ptr,
    shifts_2d: Float32Ptr,
    grad_line: Float32Ptr,
    grad_dir: Float32Ptr,
    grad_shift: Float32Ptr,
    dp: DeviceLineParams,
):
    # Same per-pose atomic-contention fix as _extract_slice_3d_pose_grad_kernel: reduce
    # across a warp before one atomic add per warp; clamp-and-mask instead of
    # early-return for out-of-bounds threads to keep the warp uniform.
    var idx = global_idx.x
    var total = Int(dp.total)
    var in_bounds = idx < total
    var idx_safe = idx if in_bounds else total - 1
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx_safe % lsh
    var vp = idx_safe // lsh
    var i_bv = vp // p.bp
    var i_bp = vp % p.bp
    var contrib = _extract_line_2d_pose_grad_pixel[interp](
        img, direction, shifts_2d, grad_line, i_bv, i_bp, x, p
    )
    if not in_bounds:
        contrib = SIMD[DType.float32, 4](0)
    var uniform = _warp_pose_uniform(vp)
    var dbase, sbase = _line_2d_pose_grad_offsets(i_bv, i_bp, p)
    _grad_add(grad_dir, dbase + 0, contrib[0], uniform)
    _grad_add(grad_dir, dbase + 1, contrib[1], uniform)
    if p.has_shifts_2d != 0:
        _grad_add(grad_shift, sbase + 0, contrib[2], uniform)
        _grad_add(grad_shift, sbase + 1, contrib[3], uniform)


def _insert_line_2d_pose_grad_kernel[
    interp: Int
](
    grad_img: Float32Ptr,
    direction: Float32Ptr,
    shifts_2d: Float32Ptr,
    lines: Float32Ptr,
    grad_dir: Float32Ptr,
    grad_shift: Float32Ptr,
    dp: DeviceLineParams,
):
    # See _extract_line_2d_pose_grad_kernel above for the reduction rationale.
    var idx = global_idx.x
    var total = Int(dp.total)
    var in_bounds = idx < total
    var idx_safe = idx if in_bounds else total - 1
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx_safe % lsh
    var vp = idx_safe // lsh
    var i_bv = vp // p.bp
    var i_bp = vp % p.bp
    var contrib = _insert_line_2d_pose_grad_pixel[interp](
        grad_img, direction, shifts_2d, lines, i_bv, i_bp, x, p
    )
    if not in_bounds:
        contrib = SIMD[DType.float32, 4](0)
    var uniform = _warp_pose_uniform(vp)
    var dbase, sbase = _line_2d_pose_grad_offsets(i_bv, i_bp, p)
    _grad_add(grad_dir, dbase + 0, contrib[0], uniform)
    _grad_add(grad_dir, dbase + 1, contrib[1], uniform)
    if p.has_shifts_2d != 0:
        _grad_add(grad_shift, sbase + 0, contrib[2], uniform)
        _grad_add(grad_shift, sbase + 1, contrib[3], uniform)


def _insert_line_2d_weight_grad_kernel[
    interp: Int
](
    gwimg: Float32Ptr,
    direction: Float32Ptr,
    grad_weight: Float32Ptr,
    dp: DeviceLineParams,
):
    var idx = global_idx.x
    if idx >= Int(dp.total):
        return
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx % lsh
    var vp = idx // lsh
    _insert_line_2d_weight_grad_pixel[interp](
        gwimg, direction, grad_weight, vp // p.bp, vp % p.bp, x, p
    )


def _extract_line_3d_pose_grad_kernel[
    interp: Int
](
    rec: Float32Ptr,
    direction: Float32Ptr,
    shifts_3d: Float32Ptr,
    grad_line: Float32Ptr,
    grad_dir: Float32Ptr,
    grad_shift_3d: Float32Ptr,
    dp: DeviceLineParams,
):
    # Same per-pose atomic-contention fix as _extract_slice_3d_pose_grad_kernel: reduce
    # across a warp before one atomic add per warp; clamp-and-mask instead of
    # early-return for out-of-bounds threads to keep the warp uniform.
    var idx = global_idx.x
    var total = Int(dp.total)
    var in_bounds = idx < total
    var idx_safe = idx if in_bounds else total - 1
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx_safe % lsh
    var vp = idx_safe // lsh
    var i_bv = vp // p.bp
    var i_bp = vp % p.bp
    var contrib = _extract_line_3d_pose_grad_pixel[interp](
        rec, direction, shifts_3d, grad_line, i_bv, i_bp, x, p
    )
    if not in_bounds:
        contrib = SIMD[DType.float32, 8](0)
    var uniform = _warp_pose_uniform(vp)
    var dbase, s3base = _line_3d_pose_grad_offsets(i_bv, i_bp, p)
    _grad_add(grad_dir, dbase + 0, contrib[0], uniform)
    _grad_add(grad_dir, dbase + 1, contrib[1], uniform)
    _grad_add(grad_dir, dbase + 2, contrib[2], uniform)
    if p.has_shifts_3d != 0:
        _grad_add(grad_shift_3d, s3base + 0, contrib[3], uniform)
        _grad_add(grad_shift_3d, s3base + 1, contrib[4], uniform)
        _grad_add(grad_shift_3d, s3base + 2, contrib[5], uniform)


def _insert_line_3d_pose_grad_kernel[
    interp: Int
](
    grad_rec: Float32Ptr,
    direction: Float32Ptr,
    shifts_3d: Float32Ptr,
    lines: Float32Ptr,
    grad_dir: Float32Ptr,
    grad_shift_3d: Float32Ptr,
    dp: DeviceLineParams,
):
    # See _extract_line_3d_pose_grad_kernel above for the reduction rationale.
    var idx = global_idx.x
    var total = Int(dp.total)
    var in_bounds = idx < total
    var idx_safe = idx if in_bounds else total - 1
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx_safe % lsh
    var vp = idx_safe // lsh
    var i_bv = vp // p.bp
    var i_bp = vp % p.bp
    var contrib = _insert_line_3d_pose_grad_pixel[interp](
        grad_rec, direction, shifts_3d, lines, i_bv, i_bp, x, p
    )
    if not in_bounds:
        contrib = SIMD[DType.float32, 8](0)
    var uniform = _warp_pose_uniform(vp)
    var dbase, s3base = _line_3d_pose_grad_offsets(i_bv, i_bp, p)
    _grad_add(grad_dir, dbase + 0, contrib[0], uniform)
    _grad_add(grad_dir, dbase + 1, contrib[1], uniform)
    _grad_add(grad_dir, dbase + 2, contrib[2], uniform)
    if p.has_shifts_3d != 0:
        _grad_add(grad_shift_3d, s3base + 0, contrib[3], uniform)
        _grad_add(grad_shift_3d, s3base + 1, contrib[4], uniform)
        _grad_add(grad_shift_3d, s3base + 2, contrib[5], uniform)


def _insert_line_3d_weight_grad_kernel[
    interp: Int
](
    gwvol: Float32Ptr,
    direction: Float32Ptr,
    grad_weight: Float32Ptr,
    dp: DeviceLineParams,
):
    var idx = global_idx.x
    if idx >= Int(dp.total):
        return
    var p = dp.to_params(interp)
    var lsh = p.proj_sidelength_half()
    var x = idx % lsh
    var vp = idx // lsh
    _insert_line_3d_weight_grad_pixel[interp](
        gwvol, direction, grad_weight, vp // p.bp, vp % p.bp, x, p
    )


def _extract_slice_3d_pose_grad_kernel[
    interp: Int
](
    rec: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    grad_proj: Float32Ptr,
    grad_rot: Float32Ptr,
    grad_shift: Float32Ptr,
    grad_shift_3d: Float32Ptr,
    grad_mag: Float32Ptr,
    dp: DeviceSliceParams,
):
    # Every pixel of a pose targets the SAME ~14-scalar gradient accumulator (far
    # more contended than the volume/projection scatter's spread-out targets), so
    # this kernel reduces across a warp before one atomic add per warp -- see the
    # module comment on `_grad_add` in _common.mojo. That requires every lane of
    # the warp to uniformly reach the reduction, so an out-of-bounds thread clamps
    # its pixel index instead of returning early, and its contribution is zeroed
    # out afterward rather than skipped.
    var idx = global_idx.x
    var total = Int(dp.total)
    var in_bounds = idx < total
    var idx_safe = idx if in_bounds else total - 1
    var p = dp.to_params(interp)
    var psh = p.proj_sidelength_half()
    var x = idx_safe % psh
    var t = idx_safe // psh
    var y = t % p.proj_sidelength
    var vp = t // p.proj_sidelength
    var i_bv = vp // p.bp
    var i_bp = vp % p.bp
    var contrib = _extract_slice_3d_pose_grad_pixel[interp](
        rec, rot, shifts_2d, shifts_3d, grad_proj, i_bv, i_bp, y, x, p
    )
    if not in_bounds:
        contrib = SIMD[DType.float32, POSE_GRAD_LANES](0)
    var uniform = _warp_pose_uniform(vp)
    var rbase, sbase, s3base = _slice_3d_pose_grad_offsets(i_bv, i_bp, p)
    _grad_add(grad_rot, rbase + 1, contrib[1], uniform)
    _grad_add(grad_rot, rbase + 2, contrib[2], uniform)
    _grad_add(grad_rot, rbase + 4, contrib[4], uniform)
    _grad_add(grad_rot, rbase + 5, contrib[5], uniform)
    _grad_add(grad_rot, rbase + 7, contrib[7], uniform)
    _grad_add(grad_rot, rbase + 8, contrib[8], uniform)
    if p.ewald_curvature != 0.0:
        _grad_add(grad_rot, rbase + 0, contrib[0], uniform)
        _grad_add(grad_rot, rbase + 3, contrib[3], uniform)
        _grad_add(grad_rot, rbase + 6, contrib[6], uniform)
    if p.has_shifts_2d != 0:
        _grad_add(grad_shift, sbase + 0, contrib[9], uniform)
        _grad_add(grad_shift, sbase + 1, contrib[10], uniform)
    if p.has_shifts_3d != 0:
        _grad_add(grad_shift_3d, s3base + 0, contrib[11], uniform)
        _grad_add(grad_shift_3d, s3base + 1, contrib[12], uniform)
        _grad_add(grad_shift_3d, s3base + 2, contrib[13], uniform)
    if p.compute_mag_grad != 0:
        # per pose (bv, bp), like the rotation: the caller sums the poses
        var mbase = vp * MAG_GRAD_WIDTH
        _grad_add(grad_mag, mbase + 0, contrib[14], uniform)
        _grad_add(grad_mag, mbase + 1, contrib[15], uniform)
        _grad_add(grad_mag, mbase + 2, contrib[16], uniform)
        _grad_add(grad_mag, mbase + 3, contrib[17], uniform)
        _grad_add(grad_mag, mbase + 4, contrib[18], uniform)


def _insert_slice_3d_pose_grad_kernel[
    interp: Int
](
    grad_rec: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    proj: Float32Ptr,
    grad_rot: Float32Ptr,
    grad_shift: Float32Ptr,
    grad_shift_3d: Float32Ptr,
    dp: DeviceSliceParams,
):
    # See the comment in _extract_slice_3d_pose_grad_kernel: same per-pose atomic-contention
    # fix, with the same clamp-and-mask instead of early-return for out-of-bounds
    # threads to keep the warp uniformly reaching the reduction.
    var idx = global_idx.x
    var total = Int(dp.total)
    var in_bounds = idx < total
    var idx_safe = idx if in_bounds else total - 1
    var p = dp.to_params(interp)
    var psh = p.proj_sidelength_half()
    var x = idx_safe % psh
    var t = idx_safe // psh
    var y = t % p.proj_sidelength
    var vp = t // p.proj_sidelength
    var i_bv = vp // p.bp
    var i_bp = vp % p.bp
    var contrib = _insert_slice_3d_pose_grad_pixel[interp](
        grad_rec, rot, shifts_2d, shifts_3d, proj, i_bv, i_bp, y, x, p
    )
    if not in_bounds:
        contrib = SIMD[DType.float32, POSE_GRAD_LANES](0)
    var uniform = _warp_pose_uniform(vp)
    var rbase, sbase, s3base = _slice_3d_pose_grad_offsets(i_bv, i_bp, p)
    _grad_add(grad_rot, rbase + 1, contrib[1], uniform)
    _grad_add(grad_rot, rbase + 2, contrib[2], uniform)
    _grad_add(grad_rot, rbase + 4, contrib[4], uniform)
    _grad_add(grad_rot, rbase + 5, contrib[5], uniform)
    _grad_add(grad_rot, rbase + 7, contrib[7], uniform)
    _grad_add(grad_rot, rbase + 8, contrib[8], uniform)
    if p.ewald_curvature != 0.0:
        _grad_add(grad_rot, rbase + 0, contrib[0], uniform)
        _grad_add(grad_rot, rbase + 3, contrib[3], uniform)
        _grad_add(grad_rot, rbase + 6, contrib[6], uniform)
    if p.has_shifts_2d != 0:
        _grad_add(grad_shift, sbase + 0, contrib[9], uniform)
        _grad_add(grad_shift, sbase + 1, contrib[10], uniform)
    if p.has_shifts_3d != 0:
        _grad_add(grad_shift_3d, s3base + 0, contrib[11], uniform)
        _grad_add(grad_shift_3d, s3base + 1, contrib[12], uniform)
        _grad_add(grad_shift_3d, s3base + 2, contrib[13], uniform)


def _insert_slice_3d_weight_grad_kernel[
    interp: Int
](
    gwvol: Float32Ptr,
    rot: Float32Ptr,
    grad_weight: Float32Ptr,
    dp: DeviceSliceParams,
):
    var idx = global_idx.x
    if idx >= Int(dp.total):
        return
    var p = dp.to_params(interp)
    var psh = p.proj_sidelength_half()
    var x = idx % psh
    var t = idx // psh
    var y = t % p.proj_sidelength
    var vp = t // p.proj_sidelength
    _insert_slice_3d_weight_grad_pixel[interp](
        gwvol, rot, grad_weight, vp // p.bp, vp % p.bp, y, x, p
    )


# ---------------------------------------------------------------------------
# Launchers (pack `p` + `total` into one `DeviceSliceParams` / `DeviceLineParams`
# kernel argument)
#
# `stream_addr` selects the GPU stream the kernel is enqueued on:
#   != 0 : a foreign (torch) stream address (CUDA CUstream). Enqueuing on it
#          orders the kernel with the surrounding torch ops directly, so no full
#          device sync is needed -- the caller relies on torch's own stream.
#          CUDA callers always pass one: torch's default (NULL) stream arrives
#          as the driver's CU_STREAM_LEGACY alias, 0x1 (`_device.stream_address`).
#   == 0 : the DeviceContext's own stream (the Metal path; the caller syncs the
#          context afterwards, since Metal has no external-stream handoff).
# `ctx.stream()` and `create_external_stream(...)` are the same stream type, so
# one enqueue path serves both.
#
# Every launcher returns before enqueuing when `total` (the number of pixels to
# compute) is 0, e.g. for an empty batch of poses: `enqueue_function` rejects a
# zero `grid_dim`, and the caller's pre-zeroed outputs are already the result.
# ---------------------------------------------------------------------------


@always_inline
def _launch_extract_slice_3d[
    interp: Int
](
    ctx: DeviceContext,
    buffers: ExtractSlice3DBuffers,
    total: Int,
    p: SliceParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        # CUDA: enqueue on torch's stream (Metal has no external-stream API).
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _extract_slice_3d_gpu_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.rec,
            buffers.rot,
            buffers.shifts_2d,
            buffers.shifts_3d,
            buffers.proj,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_extract_slice_3d_gpu_kernel[interp]](
        buffers.rec,
        buffers.rot,
        buffers.shifts_2d,
        buffers.shifts_3d,
        buffers.proj,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_slice_3d_opt[
    interp: Int, opt: Int
](
    ctx: DeviceContext,
    buffers: InsertSlice3DBuffers,
    total: Int,
    p: SliceParams,
    stream_addr: Int,
) raises:
    comptime coarsen = _scatter_coarsen[interp]()
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    var divs = DeviceDivisors.from_divisors(
        p.proj_sidelength_half(), p.proj_sidelength, p.bp
    )
    var grid = ceildiv(total, SCATTER_BLOCK * coarsen)
    var block = SCATTER_BLOCK
    comptime if opt >= OPT_TILED:
        comptime TH = SLICE_TILE_BLOCK // SLICE_TILE_W
        var tiles_x = ceildiv(p.proj_sidelength_half(), SLICE_TILE_W)
        var tiles = tiles_x * ceildiv(p.proj_sidelength, TH)
        var images = total // (p.proj_sidelength * p.proj_sidelength_half())
        divs = DeviceDivisors.from_divisors(tiles_x, tiles, p.bp)
        grid = images * tiles
        block = SLICE_TILE_BLOCK
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_slice_3d_gpu_kernel[interp, coarsen, opt]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.inp,
            buffers.weights,
            buffers.rot,
            buffers.shifts_2d,
            buffers.shifts_3d,
            buffers.vol,
            buffers.wvol,
            dp,
            divs,
            grid_dim=grid,
            block_dim=block,
        )
        return
    ctx.enqueue_function[_insert_slice_3d_gpu_kernel[interp, coarsen, opt]](
        buffers.inp,
        buffers.weights,
        buffers.rot,
        buffers.shifts_2d,
        buffers.shifts_3d,
        buffers.vol,
        buffers.wvol,
        dp,
        divs,
        grid_dim=grid,
        block_dim=block,
    )


@always_inline
def _launch_insert_slice_3d[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertSlice3DBuffers,
    total: Int,
    p: SliceParams,
    stream_addr: Int,
    opt: Int,
) raises:
    """Launch at optimisation level `opt` (see `GPU_OPT_LEVELS`); the
    fast-divisor levels need every pixel index below 2**31."""
    var level = opt if total < (1 << 31) else 0  # fast divisors: 31-bit indices
    comptime for o in range(GPU_OPT_LEVELS):
        if level == o:
            _launch_insert_slice_3d_opt[interp, o](ctx, buffers, total, p, stream_addr)
            return



@always_inline
def _launch_extract_line_3d[
    interp: Int
](
    ctx: DeviceContext,
    buffers: ExtractLine3DBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _extract_line_3d_gpu_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.rec,
            buffers.direction,
            buffers.shifts_3d,
            buffers.line,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_extract_line_3d_gpu_kernel[interp]](
        buffers.rec,
        buffers.direction,
        buffers.shifts_3d,
        buffers.line,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_line_3d_opt[
    interp: Int, opt: Int
](
    ctx: DeviceContext,
    buffers: InsertLine3DBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    comptime coarsen = _scatter_coarsen[interp]()
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    var divs = DeviceDivisors.from_divisors(p.proj_sidelength_half(), p.bp, 1)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_line_3d_gpu_kernel[interp, coarsen, opt]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.inp,
            buffers.weights,
            buffers.direction,
            buffers.shifts_3d,
            buffers.vol,
            buffers.wvol,
            dp,
            divs,
            grid_dim=ceildiv(total, SCATTER_BLOCK * coarsen),
            block_dim=SCATTER_BLOCK,
        )
        return
    ctx.enqueue_function[_insert_line_3d_gpu_kernel[interp, coarsen, opt]](
        buffers.inp,
        buffers.weights,
        buffers.direction,
        buffers.shifts_3d,
        buffers.vol,
        buffers.wvol,
        dp,
        divs,
        grid_dim=ceildiv(total, SCATTER_BLOCK * coarsen),
        block_dim=SCATTER_BLOCK,
    )


@always_inline
def _launch_insert_line_3d[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertLine3DBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
    opt: Int,
) raises:
    """Launch at optimisation level `opt` (see `GPU_OPT_LEVELS`); the
    fast-divisor levels need every pixel index below 2**31."""
    var level = opt if total < (1 << 31) else 0  # fast divisors: 31-bit indices
    comptime for o in range(GPU_OPT_LEVELS):
        if level == o:
            _launch_insert_line_3d_opt[interp, o](ctx, buffers, total, p, stream_addr)
            return



@always_inline
def _launch_extract_line_2d[
    interp: Int
](
    ctx: DeviceContext,
    buffers: ExtractLine2DBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _extract_line_2d_gpu_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.img,
            buffers.direction,
            buffers.shifts_2d,
            buffers.line,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_extract_line_2d_gpu_kernel[interp]](
        buffers.img,
        buffers.direction,
        buffers.shifts_2d,
        buffers.line,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_line_2d_opt[
    interp: Int, opt: Int
](
    ctx: DeviceContext,
    buffers: InsertLine2DBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    # Bicubic 2D-line splat is only 4x4 = 16 corners/pixel -- too few to gain from
    # coarsening (see the SCATTER_COARSEN comment in _common.mojo), unlike tricubic
    # 3D's 64 corners. Always use the uncoarsened setting here, regardless of interp.
    comptime coarsen = SCATTER_COARSEN_LINEAR
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    var divs = DeviceDivisors.from_divisors(p.proj_sidelength_half(), p.bp, 1)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_line_2d_gpu_kernel[interp, coarsen, opt]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.inp,
            buffers.weights,
            buffers.direction,
            buffers.shifts_2d,
            buffers.vol,
            buffers.wvol,
            dp,
            divs,
            grid_dim=ceildiv(total, SCATTER_BLOCK * coarsen),
            block_dim=SCATTER_BLOCK,
        )
        return
    ctx.enqueue_function[_insert_line_2d_gpu_kernel[interp, coarsen, opt]](
        buffers.inp,
        buffers.weights,
        buffers.direction,
        buffers.shifts_2d,
        buffers.vol,
        buffers.wvol,
        dp,
        divs,
        grid_dim=ceildiv(total, SCATTER_BLOCK * coarsen),
        block_dim=SCATTER_BLOCK,
    )


@always_inline
def _launch_insert_line_2d[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertLine2DBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
    opt: Int,
) raises:
    """Launch at optimisation level `opt` (see `GPU_OPT_LEVELS`); the
    fast-divisor levels need every pixel index below 2**31."""
    var level = opt if total < (1 << 31) else 0  # fast divisors: 31-bit indices
    comptime for o in range(GPU_OPT_LEVELS):
        if level == o:
            _launch_insert_line_2d_opt[interp, o](ctx, buffers, total, p, stream_addr)
            return



@always_inline
def _launch_extract_line_2d_pose_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: ExtractLine2DPoseGradBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _extract_line_2d_pose_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.img,
            buffers.direction,
            buffers.shifts_2d,
            buffers.grad_line,
            buffers.grad_dir,
            buffers.grad_shift,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_extract_line_2d_pose_grad_kernel[interp]](
        buffers.img,
        buffers.direction,
        buffers.shifts_2d,
        buffers.grad_line,
        buffers.grad_dir,
        buffers.grad_shift,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_line_2d_pose_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertLine2DPoseGradBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_line_2d_pose_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.grad_img,
            buffers.direction,
            buffers.shifts_2d,
            buffers.lines,
            buffers.grad_dir,
            buffers.grad_shift,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_insert_line_2d_pose_grad_kernel[interp]](
        buffers.grad_img,
        buffers.direction,
        buffers.shifts_2d,
        buffers.lines,
        buffers.grad_dir,
        buffers.grad_shift,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_line_2d_weight_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertLine2DWeightGradBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_line_2d_weight_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.gwimg,
            buffers.direction,
            buffers.grad_weight,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_insert_line_2d_weight_grad_kernel[interp]](
        buffers.gwimg,
        buffers.direction,
        buffers.grad_weight,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_extract_line_3d_pose_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: ExtractLine3DPoseGradBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _extract_line_3d_pose_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.rec,
            buffers.direction,
            buffers.shifts_3d,
            buffers.grad_line,
            buffers.grad_dir,
            buffers.grad_shift_3d,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_extract_line_3d_pose_grad_kernel[interp]](
        buffers.rec,
        buffers.direction,
        buffers.shifts_3d,
        buffers.grad_line,
        buffers.grad_dir,
        buffers.grad_shift_3d,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_line_3d_pose_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertLine3DPoseGradBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_line_3d_pose_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.grad_rec,
            buffers.direction,
            buffers.shifts_3d,
            buffers.lines,
            buffers.grad_dir,
            buffers.grad_shift_3d,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_insert_line_3d_pose_grad_kernel[interp]](
        buffers.grad_rec,
        buffers.direction,
        buffers.shifts_3d,
        buffers.lines,
        buffers.grad_dir,
        buffers.grad_shift_3d,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_line_3d_weight_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertLine3DWeightGradBuffers,
    total: Int,
    p: LineParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_line_3d_weight_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.gwvol,
            buffers.direction,
            buffers.grad_weight,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_insert_line_3d_weight_grad_kernel[interp]](
        buffers.gwvol,
        buffers.direction,
        buffers.grad_weight,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_extract_slice_3d_pose_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: ExtractSlice3DPoseGradBuffers,
    total: Int,
    p: SliceParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _extract_slice_3d_pose_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.rec,
            buffers.rot,
            buffers.shifts_2d,
            buffers.shifts_3d,
            buffers.grad_proj,
            buffers.grad_rot,
            buffers.grad_shift,
            buffers.grad_shift_3d,
            buffers.grad_mag,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_extract_slice_3d_pose_grad_kernel[interp]](
        buffers.rec,
        buffers.rot,
        buffers.shifts_2d,
        buffers.shifts_3d,
        buffers.grad_proj,
        buffers.grad_rot,
        buffers.grad_shift,
        buffers.grad_shift_3d,
        buffers.grad_mag,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_slice_3d_pose_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertSlice3DPoseGradBuffers,
    total: Int,
    p: SliceParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_slice_3d_pose_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.grad_rec,
            buffers.rot,
            buffers.shifts_2d,
            buffers.shifts_3d,
            buffers.proj,
            buffers.grad_rot,
            buffers.grad_shift,
            buffers.grad_shift_3d,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_insert_slice_3d_pose_grad_kernel[interp]](
        buffers.grad_rec,
        buffers.rot,
        buffers.shifts_2d,
        buffers.shifts_3d,
        buffers.proj,
        buffers.grad_rot,
        buffers.grad_shift,
        buffers.grad_shift_3d,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


@always_inline
def _launch_insert_slice_3d_weight_grad[
    interp: Int
](
    ctx: DeviceContext,
    buffers: InsertSlice3DWeightGradBuffers,
    total: Int,
    p: SliceParams,
    stream_addr: Int,
) raises:
    if total <= 0:
        return  # nothing to compute: an empty grid is not launchable
    var dp = p.to_device(total)
    if stream_addr != 0:
        var stream = ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        var compiled = ctx.compile_function[
            _insert_slice_3d_weight_grad_kernel[interp]
        ]()
        stream.enqueue_function(
            compiled,
            buffers.gwvol,
            buffers.rot,
            buffers.grad_weight,
            dp,
            grid_dim=ceildiv(total, BLOCK),
            block_dim=BLOCK,
        )
        return
    ctx.enqueue_function[_insert_slice_3d_weight_grad_kernel[interp]](
        buffers.gwvol,
        buffers.rot,
        buffers.grad_weight,
        dp,
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )
