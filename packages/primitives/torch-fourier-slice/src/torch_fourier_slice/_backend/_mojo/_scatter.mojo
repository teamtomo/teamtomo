"""Scatter: atomic accumulation of a value into the rfft volume (linear / cubic).

The volume / weight volume are per-volume `TileTensor` views (`[d, h, w, 2]` and
`[d, h, w]`); accumulation is addressed through the layout via `_atomic_add_at`.
Integer voxel indices are `(z, y, x)`; the continuous sample coordinate is
`(kz, ky, kx)`.
"""

from std.math import floor

from layout import Coord, TensorLayout, TileTensor

from _common import (
    CUBIC,
    ScatterFlags,
    _atomic_add_at,
    _cubic_kernel,
    _in_nyquist_cube,
    _in_nyquist_square,
    _is_hermitian_plane,
    _rfft_pixel,
    _rfft_voxel,
)


@fieldwise_init
struct ScatterSample(Copyable, Movable):
    """One input pixel's splat: where it lands (`kz, ky, kx`) and what it adds.

    `valid` is False when the pixel splats nothing. The 2D scatters use
    `(ky, kx)` and ignore `kz`.
    """

    var valid: Bool
    var kz: Float32
    var ky: Float32
    var kx: Float32
    var vre: Float32
    var vim: Float32
    var wval: Float32

    @staticmethod
    @always_inline
    def invalid() -> Self:
        return Self(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@always_inline
def _accumulate_3d[
    L: TensorLayout
](
    vol: TileTensor[DType.float32, L, MutAnyOrigin],
    z_in: Int,
    y_in: Int,
    x_in: Int,
    vre: Float32,
    vim: Float32,
    friedel_double: Int,
):
    """Atomically add a complex value into the rfft volume with Friedel symmetry.
    """
    comptime assert vol.flat_rank == 4, "volume view must be 4D [d, h, w, 2]"
    var sidelength = Int(vol.dim[0]())
    var v = _rfft_voxel(z_in, y_in, x_in, sidelength)
    var z_eff = v.z
    var y_eff = v.y
    var x = v.x
    var fim = -vim if v.conj else vim
    _atomic_add_at(vol, Coord(z_eff, y_eff, x, 0), vre)
    _atomic_add_at(vol, Coord(z_eff, y_eff, x, 1), fim)
    # On the x = 0 and x = n/2 planes, also insert the Friedel-symmetric conjugate.
    # A self-mirror voxel gets v + conj(v) = 2 Re(v), so the plane stays Hermitian.
    # (`_rfft_voxel` returns a voxel of the grid, so its mirror is one too.)
    if friedel_double != 0 and _is_hermitian_plane(x, sidelength):
        var z_eff2 = sidelength - z_eff if z_eff != 0 else 0
        var y_eff2 = sidelength - y_eff if y_eff != 0 else 0
        _atomic_add_at(vol, Coord(z_eff2, y_eff2, x, 0), vre)
        _atomic_add_at(vol, Coord(z_eff2, y_eff2, x, 1), -fim)


@always_inline
def _accumulate_weight_3d[
    L: TensorLayout
](
    wvol: TileTensor[DType.float32, L, MutAnyOrigin],
    z_in: Int,
    y_in: Int,
    x_in: Int,
    w: Float32,
    friedel_double: Int,
):
    """Atomically add a real weight into the (real) weight volume with symmetry.
    """
    comptime assert wvol.flat_rank == 3, "weight view must be 3D [d, h, w]"
    var sidelength = Int(wvol.dim[0]())
    var v = _rfft_voxel(z_in, y_in, x_in, sidelength)
    var z_eff = v.z
    var y_eff = v.y
    var x = v.x
    _atomic_add_at(wvol, Coord(z_eff, y_eff, x), w)
    if friedel_double != 0 and _is_hermitian_plane(x, sidelength):
        var z_eff2 = sidelength - z_eff if z_eff != 0 else 0
        var y_eff2 = sidelength - y_eff if y_eff != 0 else 0
        _atomic_add_at(wvol, Coord(z_eff2, y_eff2, x), w)


@always_inline
def _splat_3d_one[
    Lv: TensorLayout, Lw: TensorLayout
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    z: Int,
    y: Int,
    x: Int,
    w: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Accumulate a single interpolation corner (data + optional weight)."""
    _accumulate_3d(vol, z, y, x, vre * w, vim * w, p.friedel_double)
    if p.has_weights != 0:
        _accumulate_weight_3d(wvol, z, y, x, wval * w, p.friedel_double)


@always_inline
def _splat_3d_linear[
    Lv: TensorLayout, Lw: TensorLayout
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    kz: Float32,
    ky: Float32,
    kx: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Trilinearly splat a complex value to the 8 surrounding voxels."""
    var kz_floor = floor(kz)
    var ky_floor = floor(ky)
    var kx_floor = floor(kx)
    var z = Int(kz_floor)
    var y = Int(ky_floor)
    var x = Int(kx_floor)
    var fz = kz - kz_floor
    var fy = ky - ky_floor
    var fx = kx - kx_floor
    var ifz = 1.0 - fz
    var ify = 1.0 - fy
    var ifx = 1.0 - fx
    _splat_3d_one(vol, wvol, p, z, y, x, ifz * ify * ifx, vre, vim, wval)
    _splat_3d_one(vol, wvol, p, z, y, x + 1, ifz * ify * fx, vre, vim, wval)
    _splat_3d_one(vol, wvol, p, z, y + 1, x, ifz * fy * ifx, vre, vim, wval)
    _splat_3d_one(vol, wvol, p, z, y + 1, x + 1, ifz * fy * fx, vre, vim, wval)
    _splat_3d_one(vol, wvol, p, z + 1, y, x, fz * ify * ifx, vre, vim, wval)
    _splat_3d_one(vol, wvol, p, z + 1, y, x + 1, fz * ify * fx, vre, vim, wval)
    _splat_3d_one(vol, wvol, p, z + 1, y + 1, x, fz * fy * ifx, vre, vim, wval)
    _splat_3d_one(vol, wvol, p, z + 1, y + 1, x + 1, fz * fy * fx, vre, vim, wval)


@always_inline
def _splat_3d_cubic[
    Lv: TensorLayout, Lw: TensorLayout
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    kz: Float32,
    ky: Float32,
    kx: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Tricubically splat a complex value to the surrounding 4x4x4 voxels."""
    var kz_floor = floor(kz)
    var ky_floor = floor(ky)
    var kx_floor = floor(kx)
    var z = Int(kz_floor)
    var y = Int(ky_floor)
    var x = Int(kx_floor)
    var fz = kz - kz_floor
    var fy = ky - ky_floor
    var fx = kx - kx_floor
    for oz in range(-1, 3):
        var wz = _cubic_kernel(fz - Float32(oz))
        for oy in range(-1, 3):
            var wzy = wz * _cubic_kernel(fy - Float32(oy))
            for ox in range(-1, 3):
                var w = wzy * _cubic_kernel(fx - Float32(ox))
                _splat_3d_one(
                    vol, wvol, p, z + oz, y + oy, x + ox, w, vre, vim, wval
                )


@always_inline
def _splat_3d[
    Lv: TensorLayout, Lw: TensorLayout, //, interp: Int
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    kz: Float32,
    ky: Float32,
    kx: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Splat a complex value (comptime interp: LINEAR = trilinear, CUBIC = tricubic).

    Points outside the Nyquist cube are dropped, mirroring `_interp_3d`.
    """
    if not _in_nyquist_cube(kz, ky, kx, Int(vol.dim[0]())):
        return
    comptime if interp == CUBIC:
        _splat_3d_cubic(vol, wvol, p, kz, ky, kx, vre, vim, wval)
    else:
        _splat_3d_linear(vol, wvol, p, kz, ky, kx, vre, vim, wval)


# ===========================================================================
# 2D image scatter (splat into a 2D rfft image; used by the 2D->1D line kernels)
#
# The image / weight image are per-image `TileTensor` views (`[h, w, 2]` and
# `[h, w]`); integer pixel indices are `(y, x)`, sample coord `(ky, kx)`.
# ===========================================================================


@always_inline
def _accumulate_2d[
    L: TensorLayout
](
    img: TileTensor[DType.float32, L, MutAnyOrigin],
    y_in: Int,
    x_in: Int,
    vre: Float32,
    vim: Float32,
    friedel_double: Int,
):
    """Atomically add a complex value into the rfft image with Friedel symmetry.
    """
    comptime assert img.flat_rank == 3, "image view must be 3D [h, w, 2]"
    var sidelength = Int(img.dim[0]())
    var v = _rfft_pixel(y_in, x_in, sidelength)
    var y_eff = v.y
    var x = v.x
    var fim = -vim if v.conj else vim
    _atomic_add_at(img, Coord(y_eff, x, 0), vre)
    _atomic_add_at(img, Coord(y_eff, x, 1), fim)
    # On the x = 0 and x = n/2 columns, also insert the Friedel-symmetric conjugate.
    # A self-mirror pixel gets v + conj(v) = 2 Re(v), so the column stays Hermitian.
    if friedel_double != 0 and _is_hermitian_plane(x, sidelength):
        var y_eff2 = sidelength - y_eff if y_eff != 0 else 0
        _atomic_add_at(img, Coord(y_eff2, x, 0), vre)
        _atomic_add_at(img, Coord(y_eff2, x, 1), -fim)


@always_inline
def _accumulate_weight_2d[
    L: TensorLayout
](
    wimg: TileTensor[DType.float32, L, MutAnyOrigin],
    y_in: Int,
    x_in: Int,
    w: Float32,
    friedel_double: Int,
):
    """Atomically add a real weight into the (real) weight image with symmetry.
    """
    comptime assert wimg.flat_rank == 2, "weight image view must be 2D [h, w]"
    var sidelength = Int(wimg.dim[0]())
    var v = _rfft_pixel(y_in, x_in, sidelength)
    var y_eff = v.y
    var x = v.x
    _atomic_add_at(wimg, Coord(y_eff, x), w)
    if friedel_double != 0 and _is_hermitian_plane(x, sidelength):
        var y_eff2 = sidelength - y_eff if y_eff != 0 else 0
        _atomic_add_at(wimg, Coord(y_eff2, x), w)


@always_inline
def _splat_2d_one[
    Lv: TensorLayout, Lw: TensorLayout
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    y: Int,
    x: Int,
    w: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Accumulate a single interpolation corner (data + optional weight)."""
    _accumulate_2d(vol, y, x, vre * w, vim * w, p.friedel_double)
    if p.has_weights != 0:
        _accumulate_weight_2d(wvol, y, x, wval * w, p.friedel_double)


@always_inline
def _splat_2d_linear[
    Lv: TensorLayout, Lw: TensorLayout
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    ky: Float32,
    kx: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Bilinearly splat a complex value to the 4 surrounding pixels."""
    var ky_floor = floor(ky)
    var kx_floor = floor(kx)
    var y = Int(ky_floor)
    var x = Int(kx_floor)
    var fy = ky - ky_floor
    var fx = kx - kx_floor
    var ify = 1.0 - fy
    var ifx = 1.0 - fx
    _splat_2d_one(vol, wvol, p, y, x, ify * ifx, vre, vim, wval)
    _splat_2d_one(vol, wvol, p, y, x + 1, ify * fx, vre, vim, wval)
    _splat_2d_one(vol, wvol, p, y + 1, x, fy * ifx, vre, vim, wval)
    _splat_2d_one(vol, wvol, p, y + 1, x + 1, fy * fx, vre, vim, wval)


@always_inline
def _splat_2d_cubic[
    Lv: TensorLayout, Lw: TensorLayout
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    ky: Float32,
    kx: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Bicubically splat a complex value to the surrounding 4x4 pixels."""
    var ky_floor = floor(ky)
    var kx_floor = floor(kx)
    var y = Int(ky_floor)
    var x = Int(kx_floor)
    var fy = ky - ky_floor
    var fx = kx - kx_floor
    for oy in range(-1, 3):
        var wy = _cubic_kernel(fy - Float32(oy))
        for ox in range(-1, 3):
            var w = wy * _cubic_kernel(fx - Float32(ox))
            _splat_2d_one(vol, wvol, p, y + oy, x + ox, w, vre, vim, wval)


@always_inline
def _splat_2d[
    Lv: TensorLayout, Lw: TensorLayout, //, interp: Int
](
    vol: TileTensor[DType.float32, Lv, MutAnyOrigin],
    wvol: TileTensor[DType.float32, Lw, MutAnyOrigin],
    p: ScatterFlags,
    ky: Float32,
    kx: Float32,
    vre: Float32,
    vim: Float32,
    wval: Float32,
):
    """Splat a complex value (comptime interp: LINEAR = bilinear, CUBIC = bicubic).

    Points outside the Nyquist square are dropped, mirroring `_interp_2d`.
    """
    if not _in_nyquist_square(ky, kx, Int(vol.dim[0]())):
        return
    comptime if interp == CUBIC:
        _splat_2d_cubic(vol, wvol, p, ky, kx, vre, vim, wval)
    else:
        _splat_2d_linear(vol, wvol, p, ky, kx, vre, vim, wval)
