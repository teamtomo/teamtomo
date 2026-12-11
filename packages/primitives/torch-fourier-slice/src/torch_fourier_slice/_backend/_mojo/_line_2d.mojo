"""Per-pixel ops for 2D->1D central-line extraction / insertion.

The exact dimensional analogue of `_line_3d.mojo` one dimension lower: sample a 2D
rfft image `[h, w, 2]` (DC at origin) along a direction `u = (u_y, u_x)` on the
circle, `k = s_x * u`, producing a 1D rfft half-line. Reuses the 2D image gather
(`_interp_2d`) and scatter (`_splat_2d`); only the coordinate setup and the 1D I/O
differ. An optional 2D (yx) shift of the image is a phase ramp along the line
(`_line_2d_shift_phase`), as the 3D shift is for a 3D line; a bare line has no
in-plane gauge.

Line pixel index into the stack is `x`; the sample coordinate is `(ky, kx)`.
"""

from std.math import cos, sin

from layout import TileTensor, row_major

from _common import (
    C2,
    Float32Ptr,
    LineParams,
    _cmul,
    _in_nyquist_square,
    _line_2d_shift_phase,
    _line_2d_k,
    _load_c2_line,
    _rfft_half,
    _store_c2_line,
    _input_line_scale,
)
from _gather import _interp_2d
from _scatter import ScatterSample, _splat_2d


@always_inline
def _extract_line_2d_pixel[
    interp: Int
](
    img: Float32Ptr,
    direction: Float32Ptr,
    shifts_2d: Float32Ptr,
    line: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    x: Int,
    p: LineParams,
):
    """Gather one output rfft pixel (i_bv, i_bp, x) of the 2D central line."""
    var coord_x = Float32(x)
    if coord_x * coord_x > p.radius_cutoff_sq:
        return  # outside the cutoff: leave the (pre-zeroed) output at 0

    var db = 0 if p.bv_rot == 1 else i_bv
    var sx = coord_x * p.oversampling
    var k = _line_2d_k(direction, (db * p.bp + i_bp) * 2, sx)

    # per-image 3D view of the rfft image [h, w, 2] (zero-copy over `img`)
    var half = _rfft_half(p.sidelength)
    var img_b = TileTensor(
        img.unsafe_offset(i_bv * p.sidelength * half * 2),
        row_major(p.sidelength, half, 2),
    )
    var val = _interp_2d[interp](img_b, k[0], k[1])

    if p.has_shifts_2d != 0:
        var phase = _line_2d_shift_phase(p, shifts_2d, i_bv, i_bp, k[0], k[1])
        val = _cmul(val, C2(cos(phase), sin(phase)))

    # per-image 3D view of the line block [bp, w, 2]
    var line_half = p.proj_sidelength_half()
    var line_b = TileTensor(
        line.unsafe_offset(i_bv * p.bp * line_half * 2),
        row_major(p.bp, line_half, 2),
    )
    _store_c2_line(line_b, i_bp, x, val)


@always_inline
def _insert_line_2d_sample(
    inp: Float32Ptr,
    weights: Float32Ptr,
    direction: Float32Ptr,
    shifts_2d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    x: Int,
    p: LineParams,
) -> ScatterSample:
    """What input rfft pixel (i_bv, i_bp, x) of the line splats, and where.

    `valid` is False for a pixel that splats nothing (see
    `_insert_slice_3d_sample`).
    """
    var coord_x = Float32(x)
    if coord_x * coord_x > p.radius_cutoff_sq:
        return ScatterSample.invalid()

    # per-image 3D view of the input line block [bp, w, 2]
    var line_half = p.proj_sidelength_half()
    var inp_b = TileTensor(
        inp.unsafe_offset(i_bv * p.bp * line_half * 2),
        row_major(p.bp, line_half, 2),
    )
    var vin = _load_c2_line(inp_b, i_bp, x)
    # an insertion counts each Hermitian pair of the input line once
    var scale: Float32 = 1.0
    if p.friedel_double != 0:
        scale = _input_line_scale(x, p.proj_sidelength)
    var vre = vin[0] * scale
    var vim = vin[1] * scale

    var db = 0 if p.bv_rot == 1 else i_bv
    var sx = coord_x * p.oversampling
    var k = _line_2d_k(direction, (db * p.bp + i_bp) * 2, sx)

    # points outside the Nyquist square are dropped, mirroring `_interp_2d`
    if not _in_nyquist_square(k[0], k[1], p.sidelength):
        return ScatterSample.invalid()
    if p.has_shifts_2d != 0:
        # conjugate phase factor (adjoint of the forward line shift)
        var phase = _line_2d_shift_phase(p, shifts_2d, i_bv, i_bp, k[0], k[1])
        var cr = cos(phase)
        var ci = sin(phase)
        var nre = vre * cr + vim * ci
        vim = -vre * ci + vim * cr
        vre = nre

    var wval: Float32 = 0.0
    if p.has_weights != 0:
        wval = scale * weights[unsafe_offset=(i_bv * p.bp + i_bp) * line_half + x]
    return ScatterSample(True, 0.0, k[0], k[1], vre, vim, wval)


@always_inline
def _insert_line_2d_pixel[
    interp: Int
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
    """Splat one input rfft pixel (i_bv, i_bp, x) of the line into the 2D image.
    """
    var s = _insert_line_2d_sample(
        inp, weights, direction, shifts_2d, i_bv, i_bp, x, p
    )
    if not s.valid:
        return
    # per-image views: complex data [h, w, 2] and real weights [h, w]
    var half = _rfft_half(p.sidelength)
    var vol_b = TileTensor(
        vol.unsafe_offset(i_bv * p.sidelength * half * 2),
        row_major(p.sidelength, half, 2),
    )
    var wvol_b = TileTensor(
        wvol.unsafe_offset(i_bv * p.sidelength * half),
        row_major(p.sidelength, half),
    )
    _splat_2d[interp](
        vol_b, wvol_b, p.scatter_flags(), s.ky, s.kx, s.vre, s.vim, s.wval
    )
