"""Per-pixel backward ops for the central-*line* pose / weight gradients.

The line analogues of `_slice_3d_grad.mojo`. A line samples along a direction
`u = (u_z, u_y, u_x)` with `k = s_x * u`, so the pose gradient is simply the
gradient w.r.t. that 3-vector: `d(value)/du_a = g_a * s_x` summed over the line.
There is no rotation matrix (hence no gauge column), no 2D image-plane shift and
no Ewald curvature; only the 3D (volume-frame) shift contributes.

The heavy machinery -- interpolation-with-spatial-gradient, the 3D-shift
coupling into the pose grad, and the weight-splat adjoint gather -- is reused
verbatim from the slice kernels; only the 1D geometry and line I/O differ.

`_line_3d_pose_grad_terms` is the pure (no side effects) core, mirroring
`_slice_3d_pose_grad_terms` in `_slice_3d_grad.mojo`: see that module's docstring for why
the caller (not this file) decides how to accumulate a pixel's contribution --
every pixel of a pose targets the same handful of scalars, so the GPU kernel
reduces across a warp first (`_device.mojo`).
"""

from std.math import cos, floor, sin

from layout import TileTensor, row_major

from _common import (
    C2,
    CUBIC,
    Float32Ptr,
    LineParams,
    _cmul,
    _cubic_kernel,
    _line_3d_k,
    _line_3d_pose_grad_offsets,
    _line_3d_shift_phase,
    _rfft_half,
    _load_c2_line,
    _in_nyquist_cube,
    _input_line_scale,
)
from _gather_grad import _interp_3d_with_grad
from _slice_3d_grad import _couple_shift_3d, _gather_weight_grad_3d, _redot


@always_inline
def _line_3d_phase_factor(
    shifts_3d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    kz: Float32,
    ky: Float32,
    kx: Float32,
    p: LineParams,
) -> C2:
    """3D-shift phase factor exp(i*phase) for this line pixel (identity if none).
    """
    if p.has_shifts_3d == 0:
        return C2(1.0, 0.0)
    var phase = _line_3d_shift_phase(p, shifts_3d, i_bv, i_bp, kz, ky, kx)
    return C2(cos(phase), sin(phase))


@always_inline
def _line_3d_pose_grad_terms(
    sx: Float32,
    kz: Float32,
    ky: Float32,
    kx: Float32,
    rot_cotangent: C2,
    gz: C2,
    gy: C2,
    gx: C2,
    shift_cotangent: C2,
    modulated: C2,
    p: LineParams,
) -> SIMD[DType.float32, 8]:
    """This line pixel's direction + 3D-shift grad contribution.

    Pure -- see `_slice_3d_pose_grad_terms` in `_slice_3d_grad.mojo`. Layout: `[dir(3),
    shift_3d(3)]` (padded from 6 to the next power of two -- SIMD widths must
    be one -- lanes 6-7 unused), `dir` matching `grad_dir`'s storage. `k = s_x
    * u`, so `d(value)/du_a = g_a * s_x`; the direction grad is `(dz, dy, dx)
    * s_x` with `d_a = Re[cotangent * conj(g_a)]`. The 3D shift term ramps
    with the rotated coordinate `(kz, ky, kx)`, as in the slice kernel.
    `shift_3d` is left zero (`p.has_shifts_3d`, uniform across a launch) when
    not active.
    """
    var dz = _redot(rot_cotangent, gz)
    var dy = _redot(rot_cotangent, gy)
    var dx = _redot(rot_cotangent, gx)
    var out = SIMD[DType.float32, 8](0)
    out[0] = dz * sx
    out[1] = dy * sx
    out[2] = dx * sx

    if p.has_shifts_3d != 0:
        var scale3 = p.two_pi_over_sidelength()
        var p3z = _cmul(C2(0.0, scale3 * kz), modulated)
        var p3y = _cmul(C2(0.0, scale3 * ky), modulated)
        var p3x = _cmul(C2(0.0, scale3 * kx), modulated)
        out[3] = _redot(shift_cotangent, p3z)
        out[4] = _redot(shift_cotangent, p3y)
        out[5] = _redot(shift_cotangent, p3x)

    return out


@always_inline
def _extract_line_3d_pose_grad_pixel[
    interp: Int
](
    rec: Float32Ptr,
    direction: Float32Ptr,
    shifts_3d: Float32Ptr,
    grad_line: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    x: Int,
    p: LineParams,
) -> SIMD[DType.float32, 8]:
    """Direction/3D-shift grad contribution for the line extraction
    (volume = rec). Pure -- see `_line_3d_pose_grad_terms`.
    """
    var coord_x = Float32(x)
    if coord_x * coord_x > p.radius_cutoff_sq:
        return SIMD[DType.float32, 8](0)
    var db = 0 if p.bv_rot == 1 else i_bv
    var sx = coord_x * p.oversampling
    var k = _line_3d_k(direction, (db * p.bp + i_bp) * 3, sx)
    var half = _rfft_half(p.sidelength)
    var rec_b = TileTensor(
        rec.unsafe_offset(i_bv * p.sidelength * p.sidelength * half * 2),
        row_major(p.sidelength, p.sidelength, half, 2),
    )
    var vg = _interp_3d_with_grad[interp](rec_b, k[0], k[1], k[2])
    var val = C2(vg[0], vg[1])
    var gz = C2(vg[2], vg[3])
    var gy = C2(vg[4], vg[5])
    var gx = C2(vg[6], vg[7])
    if p.has_shifts_3d != 0:
        var s3 = _line_3d_pose_grad_offsets(i_bv, i_bp, p)[1]
        _couple_shift_3d(
            shifts_3d, s3, p.two_pi_over_sidelength(), val, gz, gy, gx
        )
    var line_half = p.proj_sidelength_half()
    # read the cotangent through a tile view, as the forward/scatter kernels do:
    # a raw `C2(ptr[off], ptr[off + 1])` load reads zeros inside Metal kernels
    var grad_line_b = TileTensor(
        grad_line.unsafe_offset(i_bv * p.bp * line_half * 2),
        row_major(p.bp, line_half, 2),
    )
    var gp = _load_c2_line(grad_line_b, i_bp, x)
    var pf = _line_3d_phase_factor(shifts_3d, i_bv, i_bp, k[0], k[1], k[2], p)
    # direction cotangent: interp grad paired with grad_line * conj(phase); the
    # shift term pairs grad_line against the forward value modulated by the phase.
    var gpc = _cmul(gp, C2(pf[0], -pf[1]))
    var modulated = _cmul(val, pf)
    return _line_3d_pose_grad_terms(
        sx, k[0], k[1], k[2], gpc, gz, gy, gx, gp, modulated, p
    )


@always_inline
def _insert_line_3d_pose_grad_pixel[
    interp: Int
](
    grad_rec: Float32Ptr,
    direction: Float32Ptr,
    shifts_3d: Float32Ptr,
    lines: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    x: Int,
    p: LineParams,
) -> SIMD[DType.float32, 8]:
    """Direction/3D-shift grad contribution for the line insertion (volume =
    grad_data_rec). Pure -- see `_line_3d_pose_grad_terms`.
    """
    var coord_x = Float32(x)
    if coord_x * coord_x > p.radius_cutoff_sq:
        return SIMD[DType.float32, 8](0)
    var db = 0 if p.bv_rot == 1 else i_bv
    var sx = coord_x * p.oversampling
    var k = _line_3d_k(direction, (db * p.bp + i_bp) * 3, sx)
    var half = _rfft_half(p.sidelength)
    var grad_rec_b = TileTensor(
        grad_rec.unsafe_offset(i_bv * p.sidelength * p.sidelength * half * 2),
        row_major(p.sidelength, p.sidelength, half, 2),
    )
    var vg = _interp_3d_with_grad[interp](grad_rec_b, k[0], k[1], k[2])
    var val = C2(vg[0], vg[1])
    var gz = C2(vg[2], vg[3])
    var gy = C2(vg[4], vg[5])
    var gx = C2(vg[6], vg[7])
    if p.has_shifts_3d != 0:
        var s3 = _line_3d_pose_grad_offsets(i_bv, i_bp, p)[1]
        _couple_shift_3d(
            shifts_3d, s3, p.two_pi_over_sidelength(), val, gz, gy, gx
        )
    var line_half = p.proj_sidelength_half()
    var lines_b = TileTensor(
        lines.unsafe_offset(i_bv * p.bp * line_half * 2), row_major(p.bp, line_half, 2)
    )
    var pv = _load_c2_line(lines_b, i_bp, x)
    var pf = _line_3d_phase_factor(shifts_3d, i_bv, i_bp, k[0], k[1], k[2], p)
    # insertion applies the conjugate phase to the line value; both the direction
    # and shift terms pair that against the gathered grad_rec field.
    # the insertion scaled each input sample (`_input_line_scale`)
    var pvc = _cmul(pv, C2(pf[0], -pf[1])) * _input_line_scale(
        x, p.proj_sidelength
    )
    return _line_3d_pose_grad_terms(
        sx, k[0], k[1], k[2], pvc, gz, gy, gx, pvc, val, p
    )


@always_inline
def _insert_line_3d_weight_grad_pixel[
    interp: Int
](
    gwvol: Float32Ptr,
    direction: Float32Ptr,
    grad_weight: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    x: Int,
    p: LineParams,
):
    """grad w.r.t. one input line weight: gather grad_weight_rec with splat weights.
    """
    var coord_x = Float32(x)
    if coord_x * coord_x > p.radius_cutoff_sq:
        return
    var db = 0 if p.bv_rot == 1 else i_bv
    var sx = coord_x * p.oversampling
    var k = _line_3d_k(direction, (db * p.bp + i_bp) * 3, sx)
    var kz = k[0]
    var ky = k[1]
    var kx = k[2]
    # outside the Nyquist cube the splat dropped the weight, so its grad is 0
    if not _in_nyquist_cube(kz, ky, kx, p.sidelength):
        return
    var kz_floor = floor(kz)
    var ky_floor = floor(ky)
    var kx_floor = floor(kx)
    var z0 = Int(kz_floor)
    var y0 = Int(ky_floor)
    var x0 = Int(kx_floor)
    var fz = kz - kz_floor
    var fy = ky - ky_floor
    var fx = kx - kx_floor
    var acc: Float32 = 0.0
    comptime if interp == CUBIC:
        for oz in range(-1, 3):
            var wz = _cubic_kernel(fz - Float32(oz))
            for oy in range(-1, 3):
                var wzy = wz * _cubic_kernel(fy - Float32(oy))
                for ox in range(-1, 3):
                    var w = wzy * _cubic_kernel(fx - Float32(ox))
                    acc += w * _gather_weight_grad_3d(
                        gwvol,
                        i_bv,
                        p.sidelength,
                        z0 + oz,
                        y0 + oy,
                        x0 + ox,
                        p.friedel_double,
                    )
    else:
        var ifz = 1.0 - fz
        var ify = 1.0 - fy
        var ifx = 1.0 - fx
        var sl = p.sidelength
        var fd = p.friedel_double
        acc = (
            ifz
            * ify
            * ifx
            * _gather_weight_grad_3d(gwvol, i_bv, sl, z0, y0, x0, fd)
            + ifz
            * ify
            * fx
            * _gather_weight_grad_3d(gwvol, i_bv, sl, z0, y0, x0 + 1, fd)
            + ifz
            * fy
            * ifx
            * _gather_weight_grad_3d(gwvol, i_bv, sl, z0, y0 + 1, x0, fd)
            + ifz
            * fy
            * fx
            * _gather_weight_grad_3d(gwvol, i_bv, sl, z0, y0 + 1, x0 + 1, fd)
            + fz
            * ify
            * ifx
            * _gather_weight_grad_3d(gwvol, i_bv, sl, z0 + 1, y0, x0, fd)
            + fz
            * ify
            * fx
            * _gather_weight_grad_3d(gwvol, i_bv, sl, z0 + 1, y0, x0 + 1, fd)
            + fz
            * fy
            * ifx
            * _gather_weight_grad_3d(gwvol, i_bv, sl, z0 + 1, y0 + 1, x0, fd)
            + fz
            * fy
            * fx
            * _gather_weight_grad_3d(
                gwvol, i_bv, sl, z0 + 1, y0 + 1, x0 + 1, fd
            )
        )
    var line_half = p.proj_sidelength_half()
    grad_weight[unsafe_offset=(i_bv * p.bp + i_bp) * line_half + x] = (
        _input_line_scale(x, p.proj_sidelength) * acc
    )
