"""Per-pixel backward ops for gradients w.r.t. rotations, 2D / 3D shifts, the
magnification and weights.

These complement the volume/projection gradients (which are the plain
insertion / extraction adjoints). For one output pixel they compute:

- a 3x3 rotation-matrix gradient, via the chain rule through the rotated sample
  coordinate using the analytical spatial gradient of the interpolated field;
- a 2-vector gradient of the image-plane shift and a 3-vector one of the
  volume-frame shift, via the derivative of each phase ramp (the 3D shift's
  ramp follows the rotated coordinate, so it also enters the rotation gradient);
- the gradient of the anisotropic magnification, see below;
- (insertion only) a real weight gradient, the adjoint of the weight splat.

Accumulators are per pose. `_slice_3d_pose_grad_terms` is the pure (no side effects) core:
it returns one pixel's contribution as a `SIMD[DType.float32, POSE_GRAD_LANES]`
`[rot(9), shift_2d(2), shift_3d(3), mag(4), mag_scale(1)]` (padded from 19 to the
next power of two -- SIMD widths must be one -- lanes 19-31 unused) rather than
adding it in directly, so the caller (CPU driver or GPU kernel) decides how to
accumulate -- every pixel of a pose targets the *same* few scalars (unlike the
volume/projection scatter, whose targets are spread across the volume), which is
far more contended and is why the GPU kernel reduces across a warp before a single
atomic add per warp; see `_device.mojo`. `Re[a conj(b)]` for complex `(re, im)`
pairs is the lane dot product `a[0]b[0] + a[1]b[1]`.

The magnification lanes (only with `p.compute_mag_grad`) are a pose's
part of the gradient w.r.t. the one shared magnification: the pixel at frequency
`c` (yx) samples `k = R s`, `s = (sz, o M c)` with `o` the oversampling and
`sz` the Ewald offset of `(sy, sx)`, and its value carries `1 / |det A|`. So
`dL/dM_ab = o (e_a + 2 * ewald * s_a * e_z) c_b`, where `e = R^T dL/dk` is the
spatial gradient taken back through the rotation into the slice frame, and the
`mag_scale` lane is `Re[cotangent conj(value)]`, which is `1 / |det A|` times the
gradient w.r.t. that scale. The insertion splats at the same `k` with the same
scale, so its lanes are the same with the data-volume gradient as the field: the
scale lane is then `Re[splatted value conj(field)]`. The Python caller sums the
poses and chains `M` and the scale to `A`.
"""

from std.math import cos, floor, sin

from layout import TileTensor, row_major

from _common import (
    C2,
    CUBIC,
    Float32Ptr,
    SliceParams,
    _cmul,
    _cubic_kernel,
    _grad_add,
    _ewald_sz,
    _fourier_coord,
    _rfft_half,
    _rotated_coord,
    _magnified_coord,
    _slice_3d_pose_grad_offsets,
    _slice_3d_shift_phase,
    _load_c2,
    _in_nyquist_cube,
    _input_pixel_scale,
    _is_hermitian_plane,
    _rfft_voxel,
)
from _gather_grad import _interp_3d_with_grad

comptime POSE_GRAD_LANES = 32
"""Lanes of one pixel's slice pose-gradient contribution (19 used)."""

comptime MAG_GRAD_WIDTH = 5
"""Per-pose `grad_mag` entries: `M` (yy, yx, xy, xx), then the scale lane."""


@always_inline
def _redot(a: C2, b: C2) -> Float32:
    """Re[a * conj(b)] for complex values stored as (re, im)."""
    return a[0] * b[0] + a[1] * b[1]


@always_inline
def _slice_3d_phase_factor(
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    coord_y: Float32,
    coord_x: Float32,
    kz: Float32,
    ky: Float32,
    kx: Float32,
    p: SliceParams,
) -> C2:
    """Combined shift phase factor exp(i*phase) for this pixel (identity if none).
    """
    if p.has_shifts_2d == 0 and p.has_shifts_3d == 0:
        return C2(1.0, 0.0)
    var phase = _slice_3d_shift_phase(
        p, shifts_2d, shifts_3d, i_bv, i_bp, coord_y, coord_x, kz, ky, kx
    )
    return C2(cos(phase), sin(phase))


@always_inline
def _slice_3d_pose_grad_terms(
    rot: Float32Ptr,
    rot_base: Int,
    coord_y: Float32,
    coord_x: Float32,
    sx: Float32,
    sy: Float32,
    sz: Float32,
    kz: Float32,
    ky: Float32,
    kx: Float32,
    rot_cotangent: C2,
    gz: C2,
    gy: C2,
    gx: C2,
    shift_cotangent: C2,
    modulated: C2,
    p: SliceParams,
) -> SIMD[DType.float32, POSE_GRAD_LANES]:
    """This pixel's rotation (3x3), shift (2D + 3D) and magnification gradient.

    Pure -- no side effects, no accumulator pointers -- so the caller (CPU
    driver or GPU kernel) decides how to add it in. Layout: `[rot(9),
    shift_2d(2), shift_3d(3), mag(4), mag_scale(1)]`, `rot` row-major matching
    `grad_rot`'s storage (index `i` <-> `grad_rot[rbase + i]`), `mag` row-major
    (yy, yx, xy, xx) as `M`. Components gated by a uniform flag
    (`p.ewald_curvature`, `p.has_shifts_2d`, `p.has_shifts_3d`, `p.compute_mag_grad` --
    the same for every pixel in a launch) are left at their zero-initialized
    value rather than computed. `rot[rot_base:]` is this pose's rotation, which
    the magnification lanes take the spatial gradient back through.

    `rot_cotangent` is the cotangent paired with the interp spatial gradient
    (already augmented for the 3D-shift coupling by the caller);
    `shift_cotangent` / `modulated` define the phase-derivative shift term
    (shift_grad += Re[shift_cotangent * conj(i*K*coord*modulated)]). The 2D shift
    ramps with the image coords (coord_y, coord_x); the 3D shift ramps with the
    rotated sample coordinate (kz, ky, kx).
    """
    var dx = _redot(rot_cotangent, gx)
    var dy = _redot(rot_cotangent, gy)
    var dz = _redot(rot_cotangent, gz)
    var out = SIMD[DType.float32, POSE_GRAD_LANES](0)
    out[1] = dz * sy
    out[2] = dz * sx
    out[4] = dy * sy
    out[5] = dy * sx
    out[7] = dx * sy
    out[8] = dx * sx
    # z-input column: only non-zero when Ewald curvature bends the slice (sz != 0).
    if p.ewald_curvature != 0.0:
        out[0] = dz * sz
        out[3] = dy * sz
        out[6] = dx * sz

    if p.has_shifts_2d != 0:
        var scale = p.two_pi_over_proj_sidelength()
        var pgr = _cmul(C2(0.0, scale * coord_y), modulated)
        var pgc = _cmul(C2(0.0, scale * coord_x), modulated)
        out[9] = _redot(shift_cotangent, pgr)
        out[10] = _redot(shift_cotangent, pgc)

    if p.has_shifts_3d != 0:
        var scale3 = p.two_pi_over_sidelength()
        var p3z = _cmul(C2(0.0, scale3 * kz), modulated)
        var p3y = _cmul(C2(0.0, scale3 * ky), modulated)
        var p3x = _cmul(C2(0.0, scale3 * kx), modulated)
        out[11] = _redot(shift_cotangent, p3z)
        out[12] = _redot(shift_cotangent, p3y)
        out[13] = _redot(shift_cotangent, p3x)

    if p.compute_mag_grad != 0:
        # dL/ds = R^T dL/dk: the spatial gradient in the slice frame (zyx)
        var ez = (
            dz * rot[unsafe_offset=rot_base + 0]
            + dy * rot[unsafe_offset=rot_base + 3]
            + dx * rot[unsafe_offset=rot_base + 6]
        )
        var ey = (
            dz * rot[unsafe_offset=rot_base + 1]
            + dy * rot[unsafe_offset=rot_base + 4]
            + dx * rot[unsafe_offset=rot_base + 7]
        )
        var ex = (
            dz * rot[unsafe_offset=rot_base + 2]
            + dy * rot[unsafe_offset=rot_base + 5]
            + dx * rot[unsafe_offset=rot_base + 8]
        )
        # the Ewald offset sz = ewald * (sx^2 + sy^2) moves with (sy, sx)
        if p.ewald_curvature != 0.0:
            var ewald_z = 2.0 * p.ewald_curvature * ez
            ey += ewald_z * sy
            ex += ewald_z * sx
        # (sy, sx) = oversampling * M (coord_y, coord_x)
        ey *= p.oversampling
        ex *= p.oversampling
        out[14] = ey * coord_y
        out[15] = ey * coord_x
        out[16] = ex * coord_y
        out[17] = ex * coord_x
        # the value carries 1 / |det A|: Re[cotangent conj(value)]
        out[18] = _redot(shift_cotangent, modulated)

    return out


@always_inline
def _add_mag_grad(
    grad_mag: Float32Ptr,
    vp: Int,
    terms: SIMD[DType.float32, POSE_GRAD_LANES],
    warp_uniform: Bool,
):
    """Add the magnification lanes of `terms` into volume-pose `vp`'s cells.

    `grad_mag` is `(bv, bp, 5)`, per pose like the rotation gradient: the caller
    sums the poses. `warp_uniform` is as for `_grad_add`.
    """
    var base = vp * MAG_GRAD_WIDTH
    _grad_add(grad_mag, base + 0, terms[14], warp_uniform)
    _grad_add(grad_mag, base + 1, terms[15], warp_uniform)
    _grad_add(grad_mag, base + 2, terms[16], warp_uniform)
    _grad_add(grad_mag, base + 3, terms[17], warp_uniform)
    _grad_add(grad_mag, base + 4, terms[18], warp_uniform)


@always_inline
def _couple_shift_3d(
    shifts_3d: Float32Ptr,
    s3: Int,
    scale: Float32,
    val: C2,
    mut gz: C2,
    mut gy: C2,
    mut gx: C2,
):
    """Augment the spatial grads with the 3D-shift phase derivative.

    The sampled field carries `exp(i*scale3d*(k . t3d))` with `k` the rotated
    coordinate, so `d/dk_a` adds `i*scale3d*t3d_a*val` to the raw spatial grad
    `g_a`. This makes the rotation Jacobian see the 3D shift's `R`-dependence.
    `s3` is the pose's offset into `shifts_3d`, `scale` is `-2*pi / sidelength`.
    """
    var wz = scale * shifts_3d[unsafe_offset=s3]
    var wy = scale * shifts_3d[unsafe_offset=s3 + 1]
    var wx = scale * shifts_3d[unsafe_offset=s3 + 2]
    gz = C2(gz[0] - wz * val[1], gz[1] + wz * val[0])
    gy = C2(gy[0] - wy * val[1], gy[1] + wy * val[0])
    gx = C2(gx[0] - wx * val[1], gx[1] + wx * val[0])


@always_inline
def _extract_slice_3d_pose_grad_pixel[
    interp: Int
](
    rec: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    grad_proj: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    y: Int,
    x: Int,
    p: SliceParams,
) -> SIMD[DType.float32, POSE_GRAD_LANES]:
    """Rotation/shift grad contribution for the extraction (volume = rec).

    Pure -- see `_slice_3d_pose_grad_terms`. Zero for a pixel outside the radius cutoff.
    """
    var coord_y = _fourier_coord(y, p.proj_sidelength)
    var coord_x = Float32(x)
    if coord_y * coord_y + coord_x * coord_x > p.radius_cutoff_sq:
        return SIMD[DType.float32, POSE_GRAD_LANES](0)
    var sy, sx = _magnified_coord(p, coord_y, coord_x)
    var sz = _ewald_sz(p, sx, sy)
    var rb = 0 if p.bv_rot == 1 else i_bv
    var rot_base = (rb * p.bp + i_bp) * 9
    var k = _rotated_coord(rot, rot_base, sx, sy, sz)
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
    # 3D shift couples into the rotation grad: the sampled field carries the
    # phase exp(i*scale3d*k.t3d), so augment each spatial grad by d/dk of it.
    if p.has_shifts_3d != 0:
        var s3 = _slice_3d_pose_grad_offsets(i_bv, i_bp, p)[2]
        _couple_shift_3d(
            shifts_3d, s3, p.two_pi_over_sidelength(), val, gz, gy, gx
        )
    var ph = p.proj_sidelength
    var pw = p.proj_sidelength_half()
    # tile-view load: a raw `C2(ptr[off], ptr[off + 1])` reads zeros inside Metal kernels
    var grad_proj_b = TileTensor(
        grad_proj.unsafe_offset(i_bv * p.bp * ph * pw * 2), row_major(p.bp, ph, pw, 2)
    )
    # the forward scaled the sampled value by the magnification's 1 / |det A|
    var gp = _load_c2(grad_proj_b, i_bp, y, x) * p.mag_scale
    var pf = _slice_3d_phase_factor(
        shifts_2d, shifts_3d, i_bv, i_bp, coord_y, coord_x, k[0], k[1], k[2], p
    )
    # rotation cotangent: grad of interp = grad_proj * conj(phase); shift uses the
    # raw grad_proj against the forward value modulated by the phase.
    var gpc = _cmul(gp, C2(pf[0], -pf[1]))
    var modulated = _cmul(val, pf)
    return _slice_3d_pose_grad_terms(
        rot,
        rot_base,
        coord_y,
        coord_x,
        sx,
        sy,
        sz,
        k[0],
        k[1],
        k[2],
        gpc,
        gz,
        gy,
        gx,
        gp,
        modulated,
        p,
    )


@always_inline
def _insert_slice_3d_pose_grad_pixel[
    interp: Int
](
    grad_rec: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    proj: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    y: Int,
    x: Int,
    p: SliceParams,
) -> SIMD[DType.float32, POSE_GRAD_LANES]:
    """Pose and magnification grad contribution for the insertion (volume = grad_data_rec).

    Pure -- see `_slice_3d_pose_grad_terms`. Zero outside the radius cutoff; each
    pixel's term carries the scale the scatter gave it (`_input_pixel_scale`).
    """
    var coord_y = _fourier_coord(y, p.proj_sidelength)
    var coord_x = Float32(x)
    if coord_y * coord_y + coord_x * coord_x > p.radius_cutoff_sq:
        return SIMD[DType.float32, POSE_GRAD_LANES](0)
    # the scatter scaled each input pixel (`_input_pixel_scale`), and so does its grad
    var scale = _input_pixel_scale(y, x, p.proj_sidelength)
    if scale == 0.0:
        return SIMD[DType.float32, POSE_GRAD_LANES](0)
    var sy, sx = _magnified_coord(p, coord_y, coord_x)
    var sz = _ewald_sz(p, sx, sy)
    var rb = 0 if p.bv_rot == 1 else i_bv
    var rot_base = (rb * p.bp + i_bp) * 9
    var k = _rotated_coord(rot, rot_base, sx, sy, sz)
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
    # 3D shift couples into the rotation grad (same augmentation as the forward).
    if p.has_shifts_3d != 0:
        var s3 = _slice_3d_pose_grad_offsets(i_bv, i_bp, p)[2]
        _couple_shift_3d(
            shifts_3d, s3, p.two_pi_over_sidelength(), val, gz, gy, gx
        )
    var ph = p.proj_sidelength
    var pw = p.proj_sidelength_half()
    var proj_b = TileTensor(
        proj.unsafe_offset(i_bv * p.bp * ph * pw * 2), row_major(p.bp, ph, pw, 2)
    )
    var pv = _load_c2(proj_b, i_bp, y, x)
    var pf = _slice_3d_phase_factor(
        shifts_2d, shifts_3d, i_bv, i_bp, coord_y, coord_x, k[0], k[1], k[2], p
    )
    # insertion applies the conjugate phase to the projection value; both the
    # rotation and shift terms pair that against the gathered grad_rec field.
    var pvc = _cmul(pv, C2(pf[0], -pf[1])) * (scale * p.mag_scale)
    return _slice_3d_pose_grad_terms(
        rot,
        rot_base,
        coord_y,
        coord_x,
        sx,
        sy,
        sz,
        k[0],
        k[1],
        k[2],
        pvc,
        gz,
        gy,
        gx,
        pvc,
        val,
        p,
    )


# ---------------------------------------------------------------------------
# Weight gradient (insertion): adjoint of the real weight splat
# ---------------------------------------------------------------------------


@always_inline
def _gather_weight_grad_3d(
    gwvol: Float32Ptr,
    i_bv: Int,
    sidelength: Int,
    z_in: Int,
    y_in: Int,
    x_in: Int,
    friedel_double: Int,
) -> Float32:
    """Read the (real) weight-volume grad at the cell(s) the weight splat wrote.

    Transpose of `_accumulate_weight_3d`: same index/Friedel logic, summing reads.
    """
    var sidelength_half = _rfft_half(sidelength)
    var v = _rfft_voxel(z_in, y_in, x_in, sidelength)
    var z_eff = v.z
    var y_eff = v.y
    var x = v.x
    var off = (
        (i_bv * sidelength + z_eff) * sidelength + y_eff
    ) * sidelength_half + x
    var acc = gwvol[unsafe_offset=off]
    if friedel_double != 0 and _is_hermitian_plane(x, sidelength):
        var z_eff2 = sidelength - z_eff if z_eff != 0 else 0
        var y_eff2 = sidelength - y_eff if y_eff != 0 else 0
        var off2 = (
            (i_bv * sidelength + z_eff2) * sidelength + y_eff2
        ) * sidelength_half + x
        acc = acc + gwvol[unsafe_offset=off2]
    return acc


@always_inline
def _g(
    gwvol: Float32Ptr, i_bv: Int, p: SliceParams, z: Int, y: Int, x: Int
) -> Float32:
    return _gather_weight_grad_3d(
        gwvol, i_bv, p.sidelength, z, y, x, p.friedel_double
    )


@always_inline
def _insert_slice_3d_weight_grad_pixel[
    interp: Int
](
    gwvol: Float32Ptr,
    rot: Float32Ptr,
    grad_weight: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    y: Int,
    x: Int,
    p: SliceParams,
):
    """grad w.r.t. one input weight: gather grad_weight_rec with the splat weights.
    """
    var coord_y = _fourier_coord(y, p.proj_sidelength)
    var coord_x = Float32(x)
    if coord_y * coord_y + coord_x * coord_x > p.radius_cutoff_sq:
        return
    var scale = _input_pixel_scale(y, x, p.proj_sidelength)
    if scale == 0.0:
        return
    var sy, sx = _magnified_coord(p, coord_y, coord_x)
    var rb = 0 if p.bv_rot == 1 else i_bv
    var k = _rotated_coord(
        rot, (rb * p.bp + i_bp) * 9, sx, sy, _ewald_sz(p, sx, sy)
    )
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
        acc = (
            ifz * ify * ifx * _g(gwvol, i_bv, p, z0, y0, x0)
            + ifz * ify * fx * _g(gwvol, i_bv, p, z0, y0, x0 + 1)
            + ifz * fy * ifx * _g(gwvol, i_bv, p, z0, y0 + 1, x0)
            + ifz * fy * fx * _g(gwvol, i_bv, p, z0, y0 + 1, x0 + 1)
            + fz * ify * ifx * _g(gwvol, i_bv, p, z0 + 1, y0, x0)
            + fz * ify * fx * _g(gwvol, i_bv, p, z0 + 1, y0, x0 + 1)
            + fz * fy * ifx * _g(gwvol, i_bv, p, z0 + 1, y0 + 1, x0)
            + fz * fy * fx * _g(gwvol, i_bv, p, z0 + 1, y0 + 1, x0 + 1)
        )
    var off = (
        (i_bv * p.bp + i_bp) * p.proj_sidelength + y
    ) * p.proj_sidelength_half() + x
    grad_weight[unsafe_offset=off] = scale * p.mag_scale * acc
