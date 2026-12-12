"""Per-pixel ops shared by the CPU loops and the GPU threads.

One forward pixel gathers a sample; one scatter pixel splats a sample. Pixel
indices into the projection are `(y, x)`; the sample coordinate is
`(kz, ky, kx)`.
"""

from std.math import cos, sin

from layout import TileTensor, row_major

from _common import (
    C2,
    Float32Ptr,
    SliceParams,
    _cmul,
    _ewald_sz,
    _fourier_coord,
    _in_nyquist_cube,
    _input_pixel_scale,
    _load_c2,
    _magnified_coord,
    _rfft_half,
    _rotated_coord,
    _slice_3d_shift_phase,
    _store_c2,
)
from _gather import _interp_3d
from _scatter import ScatterSample, _splat_3d


@always_inline
def _extract_slice_3d_pixel[
    interp: Int
](
    rec: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    proj: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    y: Int,
    x: Int,
    p: SliceParams,
):
    """Gather one output rfft pixel (i_bv, i_bp, y, x) of the central slice."""
    var coord_y = _fourier_coord(y, p.proj_sidelength)
    var coord_x = Float32(x)
    if coord_y * coord_y + coord_x * coord_x > p.radius_cutoff_sq:
        return  # outside the cutoff: leave the (pre-zeroed) output at 0

    var rb = 0 if p.bv_rot == 1 else i_bv
    var sy, sx = _magnified_coord(p, coord_y, coord_x)
    var k = _rotated_coord(
        rot, (rb * p.bp + i_bp) * 9, sx, sy, _ewald_sz(p, sx, sy)
    )
    # per-volume 4D view of the rfft cube [d, h, w, 2] (zero-copy over `rec`)
    var half = _rfft_half(p.sidelength)
    var rec_b = TileTensor(
        rec.unsafe_offset(i_bv * p.sidelength * p.sidelength * half * 2),
        row_major(p.sidelength, p.sidelength, half, 2),
    )
    var val = _interp_3d[interp](rec_b, k[0], k[1], k[2]) * p.mag_scale

    if p.has_shifts_2d != 0 or p.has_shifts_3d != 0:
        var phase = _slice_3d_shift_phase(
            p,
            shifts_2d,
            shifts_3d,
            i_bv,
            i_bp,
            coord_y,
            coord_x,
            k[0],
            k[1],
            k[2],
        )
        val = _cmul(val, C2(cos(phase), sin(phase)))

    # per-volume 4D view of the projection block [bp, h, w, 2]
    var proj_half = p.proj_sidelength_half()
    var proj_b = TileTensor(
        proj.unsafe_offset(i_bv * p.bp * p.proj_sidelength * proj_half * 2),
        row_major(p.bp, p.proj_sidelength, proj_half, 2),
    )
    _store_c2(proj_b, i_bp, y, x, val)


@always_inline
def _insert_slice_3d_sample(
    inp: Float32Ptr,
    weights: Float32Ptr,
    rot: Float32Ptr,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    y: Int,
    x: Int,
    p: SliceParams,
) -> ScatterSample:
    """What input rfft pixel (i_bv, i_bp, y, x) splats, and where (adjoint).

    `valid` is False for a pixel that splats nothing: past the cutoff, the
    redundant half of a Hermitian pair, or outside the Nyquist cube.
    """
    var coord_y = _fourier_coord(y, p.proj_sidelength)
    var coord_x = Float32(x)
    if coord_y * coord_y + coord_x * coord_x > p.radius_cutoff_sq:
        return ScatterSample.invalid()
    # backprojection counts each Hermitian pair of the input image once
    var scale: Float32 = 1.0
    if p.skip_redundant != 0:
        scale = _input_pixel_scale(y, x, p.proj_sidelength)
        if scale == 0.0:
            return ScatterSample.invalid()

    # per-volume 4D view of the input projection block [bp, h, w, 2]
    var proj_half = p.proj_sidelength_half()
    var inp_b = TileTensor(
        inp.unsafe_offset(i_bv * p.bp * p.proj_sidelength * proj_half * 2),
        row_major(p.bp, p.proj_sidelength, proj_half, 2),
    )
    var vin = _load_c2(inp_b, i_bp, y, x)
    # the magnification's intensity scale too (the adjoint of the extraction's)
    scale = scale * p.mag_scale
    var vre = vin[0] * scale
    var vim = vin[1] * scale

    # the 3D shift phase needs the rotated coordinate, so compute `k` first
    var rb = 0 if p.bv_rot == 1 else i_bv
    var sy, sx = _magnified_coord(p, coord_y, coord_x)
    var k = _rotated_coord(
        rot, (rb * p.bp + i_bp) * 9, sx, sy, _ewald_sz(p, sx, sy)
    )
    # points outside the Nyquist cube are dropped, mirroring `_interp_3d`
    if not _in_nyquist_cube(k[0], k[1], k[2], p.sidelength):
        return ScatterSample.invalid()
    if p.has_shifts_2d != 0 or p.has_shifts_3d != 0:
        # conjugate combined phase factor (adjoint of the forward shift)
        var phase = _slice_3d_shift_phase(
            p,
            shifts_2d,
            shifts_3d,
            i_bv,
            i_bp,
            coord_y,
            coord_x,
            k[0],
            k[1],
            k[2],
        )
        var cr = cos(phase)
        var ci = sin(phase)
        var nre = vre * cr + vim * ci
        vim = -vre * ci + vim * cr
        vre = nre

    var wval: Float32 = 0.0
    if p.has_weights != 0:
        wval = (
            scale
            * weights[
                unsafe_offset=(
                    ((i_bv * p.bp + i_bp) * p.proj_sidelength + y)
                    * p.proj_sidelength_half()
                    + x
                )
            ]
        )
    return ScatterSample(True, k[0], k[1], k[2], vre, vim, wval)


@always_inline
def _insert_slice_3d_pixel[
    interp: Int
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
    """Splat one input rfft pixel (i_bv, i_bp, y, x) into the volume (adjoint).
    """
    var s = _insert_slice_3d_sample(
        inp, weights, rot, shifts_2d, shifts_3d, i_bv, i_bp, y, x, p
    )
    if not s.valid:
        return
    # per-volume views: complex data [d, h, w, 2] and real weights [d, h, w]
    var half = _rfft_half(p.sidelength)
    var vol_b = TileTensor(
        vol.unsafe_offset(i_bv * p.sidelength * p.sidelength * half * 2),
        row_major(p.sidelength, p.sidelength, half, 2),
    )
    var wvol_b = TileTensor(
        wvol.unsafe_offset(i_bv * p.sidelength * p.sidelength * half),
        row_major(p.sidelength, p.sidelength, half),
    )
    _splat_3d[interp](
        vol_b,
        wvol_b,
        p.scatter_flags(),
        s.kz,
        s.ky,
        s.kx,
        s.vre,
        s.vim,
        s.wval,
    )
