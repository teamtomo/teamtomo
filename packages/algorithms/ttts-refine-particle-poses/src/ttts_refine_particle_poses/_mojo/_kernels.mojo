"""The GPU kernels. Each has a torch reference in `scoring.py`.

- `correlate_kernel`, one thread per pixel: project the reference, multiply by the
  tilt's transfer function and scale, and correlate with the data.
- `sum_tilts_kernel`, one thread per pose and offset: read every tilt's correlation
  map at the offset's projection, by cubic interpolation, and add them up.
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import floor
from std.memory import MutOpaquePointer

from layout import TensorLayout, TileTensor, row_major
from max.gpu import global_idx

comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime C2 = SIMD[DType.float32, 2]
comptime BLOCK = 256


@fieldwise_init
struct Params(Copyable, DevicePassable, Movable):
    """Array sizes: particles, rotations, tilts, image and volume sides, offsets.

    For `sum_tilts_kernel`, `b` is the side of the maps.
    """

    comptime device_type = Self

    var n: Int64
    var r: Int64
    var t: Int64
    var b: Int64
    var d: Int64
    var j: Int64

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "Params"


@always_inline
def _load[
    L: TensorLayout
](array: TileTensor[DType.float32, L, MutAnyOrigin], i: Int) -> C2:
    """Complex value `i`. Loading the pair from a raw pointer reads zeros on Metal."""
    comptime assert array.flat_rank == 2
    return C2(
        rebind[Scalar[DType.float32]](array[i, 0]),
        rebind[Scalar[DType.float32]](array[i, 1]),
    )


@always_inline
def _trilinear(
    reference: F32Ptr, kz_in: Float32, ky_in: Float32, kx_in: Float32, d: Int
) -> C2:
    """Interpolate an rfft volume of side `d` at a frequency inside Nyquist.

    A point with negative x is read as the conjugate of its opposite, which is stored.
    """
    var sign = Float32(-1) if kx_in < 0 else Float32(1)
    var kz = kz_in * sign
    var ky = ky_in * sign
    var kx = kx_in * sign
    var z0 = floor(kz)
    var y0 = floor(ky)
    var x0 = floor(kx)
    var fz = kz - z0
    var fy = ky - y0
    var fx = kx - x0
    var row = d // 2 + 1
    var voxels = TileTensor(reference, row_major(d * d * row, 2))
    var out = C2(0, 0)
    for i in range(8):
        var oz = i >> 2
        var oy = (i >> 1) & 1
        var ox = i & 1
        var z = Int(z0) + oz
        var y = Int(y0) + oy
        if z < 0:
            z += d
        if y < 0:
            y += d
        var voxel = (z * d + y) * row + Int(x0) + ox
        var w = (
            (fz if oz == 1 else 1 - fz)
            * (fy if oy == 1 else 1 - fy)
            * (fx if ox == 1 else 1 - fx)
        )
        out += w * _load(voxels, voxel)
    return C2(out[0], out[1] * sign)


def correlate_kernel(
    reference: F32Ptr,  # (d, d, d // 2 + 1) complex
    poses: F32Ptr,  # (n, r, t, 3, 3) image to reference, zyx
    dft: F32Ptr,  # (n, t, b, b // 2 + 1) complex
    transfer: F32Ptr,  # (n, t, b, b // 2 + 1)
    scale: F32Ptr,  # (n, t)
    product: F32Ptr,  # out (n, r, t, b, b // 2 + 1) complex
    power: F32Ptr,  # out (n, r, t, b, b // 2 + 1)
    p: Params,
):
    var i = global_idx.x
    var r = Int(p.r)
    var t = Int(p.t)
    var b = Int(p.b)
    var d = Int(p.d)
    var w = b // 2 + 1
    if i >= Int(p.n) * r * t * b * w:
        return
    var x = i % w
    var rest = i // w
    var y = rest % b
    var pose = rest // b
    var tilt = pose % t
    var particle = pose // t // r
    var image = particle * t + tilt
    var pixel = (image * b + y) * w + x

    var h = transfer[unsafe_offset=pixel]
    if h == 0:
        product[unsafe_offset=2 * i] = 0
        product[unsafe_offset=2 * i + 1] = 0
        power[unsafe_offset=i] = 0
        return
    var pad = Float32(d // b)
    var ky = Float32(y if y < b - b // 2 else y - b) * pad
    var kx = Float32(x) * pad
    var m = 9 * pose
    var value = _trilinear(
        reference,
        poses[unsafe_offset=m + 1] * ky + poses[unsafe_offset=m + 2] * kx,
        poses[unsafe_offset=m + 4] * ky + poses[unsafe_offset=m + 5] * kx,
        poses[unsafe_offset=m + 7] * ky + poses[unsafe_offset=m + 8] * kx,
        d,
    )
    var model = value * h * scale[unsafe_offset=image]
    var hermitian = Float32(1.0) if x == 0 else Float32(2.0)
    var data = _load(TileTensor(dft, row_major(Int(p.n) * t * b * w, 2)), pixel)
    product[unsafe_offset=2 * i] = hermitian * (data[0] * model[0] + data[1] * model[1])
    product[unsafe_offset=2 * i + 1] = hermitian * (data[1] * model[0] - data[0] * model[1])
    power[unsafe_offset=i] = hermitian * (model[0] * model[0] + model[1] * model[1])


@always_inline
def _cubic(f: Float32) -> SIMD[DType.float32, 4]:
    """Catmull-Rom weights of the samples at -1, 0, 1 and 2."""
    return SIMD[DType.float32, 4](
        ((2 - f) * f - 1) * f / 2,
        ((3 * f - 5) * f * f + 2) / 2,
        ((4 - 3 * f) * f + 1) * f / 2,
        (f - 1) * f * f / 2,
    )


def sum_tilts_kernel(
    maps: F32Ptr,  # (n, r, t, b, b)
    yx: F32Ptr,  # (n, j, t, 2)
    total: F32Ptr,  # out (n, r, j)
    p: Params,
):
    var i = global_idx.x
    var j = Int(p.j)
    var t = Int(p.t)
    var b = Int(p.b)
    if i >= Int(p.n) * Int(p.r) * j:
        return
    var pose = i // j
    var offset = pose // Int(p.r) * j + i % j
    var acc = Float32(0)
    for tilt in range(t):
        var c = 2 * (offset * t + tilt)
        var y = yx[unsafe_offset=c]
        var x = yx[unsafe_offset=c + 1]
        var y0 = floor(y)
        var x0 = floor(x)
        var wy = _cubic(y - y0)
        var wx = _cubic(x - x0)
        var first = (pose * t + tilt) * b * b + (Int(y0) - 1) * b + Int(x0) - 1
        comptime for row in range(4):
            var line = Float32(0)
            comptime for column in range(4):
                line += (
                    wx[column] * maps[unsafe_offset=first + row * b + column]
                )
            acc += wy[row] * line
    total[unsafe_offset=i] = acc
