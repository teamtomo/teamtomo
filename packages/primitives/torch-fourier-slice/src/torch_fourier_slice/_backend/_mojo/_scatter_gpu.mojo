"""GPU scatter with separable stored addresses (the insertion kernels' fast path).

The generic scatter (`_scatter.mojo`) maps every stencil corner to its stored
rfft voxel on its own (`_rfft_voxel`: fold, wrap, conjugate) and addresses it
through the volume's layout. For most samples none of that varies across the
stencil, and the stored index of a corner is separable: its z, y and x each
depend on one axis of the stencil only. These functions compute the stored
indices once per axis and add each corner with two integer adds, which on Apple
GPUs (no 64-bit integer ALU) is most of the per-corner cost.

The fast path needs a stencil that

- lies at positive x: a sample at negative x is first mirrored, by Hermitian
  symmetry, to its conjugate at `-k` (the interpolation kernels are even, so
  the mirrored stencil gets the same weights on the mirrored voxels);
- doesn't touch the Hermitian planes `x = 0` and (even `n`) `x = n/2`, which
  the generic scatter also adds mirrored (Friedel doubling);
- needs no periodic wrap in y or z.

Other samples (a few percent, near those planes) take the generic scatter.

GPU only: imported by `_device.mojo`.
"""

from std.atomic import Atomic, Ordering
from std.math import floor

from layout import TileTensor, row_major

from _common import CUBIC, Float32Ptr, ScatterFlags, _cubic_kernel, _rfft_half
from _scatter import (
    ScatterSample,
    _splat_2d_cubic,
    _splat_2d_linear,
    _splat_3d_cubic,
    _splat_3d_linear,
)


@always_inline
def _stencil_lo[interp: Int]() -> Int:
    """Offset of the stencil's first voxel from `floor(k)`: -1 cubic, 0 linear.
    """
    comptime if interp == CUBIC:
        return -1
    else:
        return 0


@always_inline
def _stencil_width[interp: Int]() -> Int:
    """Voxels the stencil spans along each axis: 4 cubic, 2 linear."""
    comptime if interp == CUBIC:
        return 4
    else:
        return 2


@always_inline
def _axis_weights[interp: Int](f: Float32) -> SIMD[DType.float32, 4]:
    """The 1D stencil weights along one axis, for fractional offset `f`.

    The same terms as `_splat_3d_linear` / `_splat_3d_cubic`; only the first
    `_stencil_width[interp]()` entries are used.
    """
    var w = SIMD[DType.float32, 4](0.0)
    comptime if interp == CUBIC:
        comptime for i in range(4):
            w[i] = _cubic_kernel(f - Float32(i - 1))
    else:
        w[0] = 1.0 - f
        w[1] = f
    return w


@always_inline
def _add(p: Float32Ptr, offset: Int, v: Float32):
    _ = Atomic.fetch_add[ordering=Ordering.RELAXED](p.unsafe_offset(offset), v)


@always_inline
def _fast_path_x(x: Int, W: Int, n: Int) -> Bool:
    """Whether stencil x-columns `[x, x + W)` are stored, at positive x and
    off the Hermitian planes (`x = 0`, and `x = n/2` for even `n`)."""
    return x >= 1 and x + W - 1 < n // 2 + (n % 2)


@always_inline
def _fast_path_yz(y: Int, W: Int, n: Int) -> Bool:
    """Whether stencil rows `[y, y + W)` lie in the stored range (no wrap)."""
    var hi = n // 2
    return y >= hi - n + 1 and y + W - 1 <= hi


@always_inline
def _splat_3d_separable[
    interp: Int
](
    vol: Float32Ptr,
    wvol: Float32Ptr,
    n: Int,
    flags: ScatterFlags,
    s: ScatterSample,
):
    """`_splat_3d` of a valid sample into one rfft volume (`vol` `[n, n, n//2+1, 2]`,
    `wvol` `[n, n, n//2+1]`), with separable addresses where it can."""
    comptime lo = _stencil_lo[interp]()
    comptime W = _stencil_width[interp]()
    var flip = s.kx < 0
    var kz = -s.kz if flip else s.kz
    var ky = -s.ky if flip else s.ky
    var kx = -s.kx if flip else s.kx
    var vim = -s.vim if flip else s.vim
    var kz_floor = floor(kz)
    var ky_floor = floor(ky)
    var kx_floor = floor(kx)
    var z = Int(kz_floor) + lo
    var y = Int(ky_floor) + lo
    var x = Int(kx_floor) + lo
    var half = _rfft_half(n)
    if not (
        _fast_path_x(x, W, n)
        and _fast_path_yz(y, W, n)
        and _fast_path_yz(z, W, n)
    ):
        var vol_b = TileTensor(vol, row_major(n, n, half, 2))
        var wvol_b = TileTensor(wvol, row_major(n, n, half))
        comptime if interp == CUBIC:
            _splat_3d_cubic(
                vol_b, wvol_b, flags, s.kz, s.ky, s.kx, s.vre, s.vim, s.wval
            )
        else:
            _splat_3d_linear(
                vol_b, wvol_b, flags, s.kz, s.ky, s.kx, s.vre, s.vim, s.wval
            )
        return
    var wz = _axis_weights[interp](kz - kz_floor)
    var wy = _axis_weights[interp](ky - ky_floor)
    var wx = _axis_weights[interp](kx - kx_floor)
    for dz in range(W):  # a runtime loop: unrolled, cubic spills
        var zs = z + dz
        zs = zs + n if zs < 0 else zs
        comptime for dy in range(W):
            var ys = y + dy
            ys = ys + n if ys < 0 else ys
            var row = (zs * n + ys) * half + x  # weight index of the row's dx = 0
            var wzy = wz[dz] * wy[dy]
            comptime for dx in range(W):
                var w = wzy * wx[dx]
                var c = row + dx
                _add(vol, 2 * c, s.vre * w)
                _add(vol, 2 * c + 1, vim * w)
                if flags.has_weights != 0:
                    _add(wvol, c, s.wval * w)


@always_inline
def _splat_2d_separable[
    interp: Int
](
    img: Float32Ptr,
    wimg: Float32Ptr,
    n: Int,
    flags: ScatterFlags,
    s: ScatterSample,
):
    """`_splat_2d` of a valid sample into one rfft image (`img` `[n, n//2+1, 2]`,
    `wimg` `[n, n//2+1]`), with separable addresses where it can."""
    comptime lo = _stencil_lo[interp]()
    comptime W = _stencil_width[interp]()
    var flip = s.kx < 0
    var ky = -s.ky if flip else s.ky
    var kx = -s.kx if flip else s.kx
    var vim = -s.vim if flip else s.vim
    var ky_floor = floor(ky)
    var kx_floor = floor(kx)
    var y = Int(ky_floor) + lo
    var x = Int(kx_floor) + lo
    var half = _rfft_half(n)
    if not (_fast_path_x(x, W, n) and _fast_path_yz(y, W, n)):
        var img_b = TileTensor(img, row_major(n, half, 2))
        var wimg_b = TileTensor(wimg, row_major(n, half))
        comptime if interp == CUBIC:
            _splat_2d_cubic(
                img_b, wimg_b, flags, s.ky, s.kx, s.vre, s.vim, s.wval
            )
        else:
            _splat_2d_linear(
                img_b, wimg_b, flags, s.ky, s.kx, s.vre, s.vim, s.wval
            )
        return
    var wy = _axis_weights[interp](ky - ky_floor)
    var wx = _axis_weights[interp](kx - kx_floor)
    comptime for dy in range(W):
        var ys = y + dy
        ys = ys + n if ys < 0 else ys
        var row = ys * half + x
        comptime for dx in range(W):
            var w = wy[dy] * wx[dx]
            var c = row + dx
            _add(img, 2 * c, s.vre * w)
            _add(img, 2 * c + 1, vim * w)
            if flags.has_weights != 0:
                _add(wimg, c, s.wval * w)
