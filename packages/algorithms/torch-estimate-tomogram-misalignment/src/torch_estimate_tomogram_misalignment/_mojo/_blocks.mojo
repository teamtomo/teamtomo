"""Fused kernels for `Conv3d(3x3x3) -> GroupNorm(8) -> SiLU` blocks, and their
gradient with respect to the input, for frozen weights.

Each level keeps one buffer, the raw convolution output `y` (channels last). A
kernel that writes `y` also sums `y` and `y^2` per channel, so the normalisation
is known when the kernel ends, and the next kernel applies it (one scale and one
offset per channel) and the SiLU as it loads `y`. The backward pass mirrors this:
with `n = (y - mean) / s`, the gradient at the convolution output is
`(g - mean(g) - n mean(g n)) / s` for the gradient `g` at the group norm's
normalised values, so a kernel writes `g`, sums `g` and `g n`, and the next
kernel applies the normalisation's adjoint as it loads `g` and `y`.

Buffers, per patch: `y` and `g` are (D, D, D, C); `partials` is (tiles, 2, C), the
sums over one threadgroup's voxels; `norm` is (FIELDS, C).
Weights are (27, C_in, C_out) for the forward kernels and (27, C_out, C_in) for
the backward ones, taps in zyx order.

The torch definition these must match is `model._ConvBlock`.
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import exp
from std.memory import AddressSpace, MutOpaquePointer, stack_allocation

from max.gpu import barrier, block_idx, thread_idx

comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime F4 = SIMD[DType.float32, 4]
# dtype of the stored activations and gradients (`y`, `g`); arithmetic is float32
comptime ST = DType.float16
comptime SPtr = Pointer[Scalar[ST], UntrackedOrigin[mut=True]]
# dtype of the weights, and of the convolutions' multiply-accumulates
comptime WT = DType.float16
comptime MT = DType.float32
comptime WPtr = Pointer[Scalar[WT], UntrackedOrigin[mut=True]]
comptime M4 = SIMD[MT, 4]
comptime GROUPS = 8
comptime EPS = Float32(1e-5)

# threadgroups are TILE^3 threads
comptime TILE = 4
comptime THREADS = TILE * TILE * TILE

# fields of `norm`
comptime SCALE = 0  # activation input z = y * SCALE + OFFSET
comptime OFFSET = 1
comptime GAMMA = 2
comptime INV_S = 3  # normalised value n = y * INV_S + CENTER
comptime CENTER = 4
comptime G_Y = 5  # gradient at y = g * INV_S + y * G_Y + G_1
comptime G_1 = 6
comptime FIELDS = 7


@always_inline
def tiles_per_axis(threads: Int) -> Int:
    return (threads + TILE - 1) // TILE


@always_inline
def load4(p: F32Ptr, i: Int32) -> F4:
    return p.unsafe_offset(Int(i)).unsafe_load[width=4]()


@always_inline
def store4(p: F32Ptr, i: Int32, v: F4):
    p.unsafe_offset(Int(i)).unsafe_store(v)


@always_inline
def load4s(p: SPtr, i: Int32) -> F4:
    return p.unsafe_offset(Int(i)).unsafe_load[width=4]().cast[DType.float32]()


@always_inline
def store4s(p: SPtr, i: Int32, v: F4):
    p.unsafe_offset(Int(i)).unsafe_store(v.cast[ST]())


@always_inline
def load4w(p: WPtr, i: Int32) -> F4:
    return p.unsafe_offset(Int(i)).unsafe_load[width=4]().cast[DType.float32]()


@always_inline
def load4m(p: WPtr, i: Int32) -> M4:
    return p.unsafe_offset(Int(i)).unsafe_load[width=4]().cast[MT]()


@always_inline
def sigmoid(z: F4) -> F4:
    return 1.0 / (1.0 + exp(-z))


@always_inline
def write_partials[
    C: Int, CH: Int
](
    a: Array[F4, CH // 4],
    b: Array[F4, CH // 4],
    partials: F32Ptr,
    slot: Int32,
    first: Int32,
):
    """Sum each thread's (a, b) over the threadgroup, into this tile's slot."""
    var shared = stack_allocation[
        THREADS * 2 * CH, Float32, address_space=AddressSpace.shared
    ]()
    var t = thread_idx.x + TILE * (thread_idx.y + TILE * thread_idx.z)
    comptime for q in range(CH // 4):
        comptime for c in range(4):
            shared[unsafe_offset=(4 * q + c) * THREADS + t] = a[q][c]
            shared[unsafe_offset=(CH + 4 * q + c) * THREADS + t] = b[q][c]
    barrier()
    if t < 2 * CH:
        var total: Float32 = 0
        for i in range(THREADS):
            total += shared[unsafe_offset=t * THREADS + i]
        var stat = Int32(t // CH)
        partials[
            unsafe_offset=Int((slot * 2 + stat) * Int32(C) + first) + t % CH
        ] = total


def forward_first_kernel[
    CO: Int, D: Int, RUN: Int
](
    x: F32Ptr,  # (N, D, D, D)
    w: WPtr,  # (27, 1, CO)
    bias: F32Ptr,
    y: SPtr,  # out (N, D, D, D, CO)
    partials: F32Ptr,
):
    """Stride 1 convolution of one channel. A thread computes RUN voxels along x.

    It walks along x with three partly summed outputs, so each input is read once
    per thread rather than once per tap.
    """
    comptime Q = CO // 4
    comptime TX = tiles_per_axis(D // RUN)
    comptime TY = tiles_per_axis(D)
    comptime Dn = Int32(D)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(TY)
    var tz = bz - patch * Int32(TY)
    var oz = tz * TILE + Int32(thread_idx.z)
    var oy = Int32(block_idx.y) * TILE + Int32(thread_idx.y)
    var x0 = (Int32(block_idx.x) * TILE + Int32(thread_idx.x)) * Int32(RUN)
    var sums = Array[F4, Q](fill=F4(0))
    var squares = Array[F4, Q](fill=F4(0))
    var base = patch * Dn * Dn * Dn
    if x0 < Dn and oy < Dn and oz < Dn:
        var b = Array[F4, Q](fill=F4(0))
        comptime for q in range(Q):
            b[q] = load4(bias, Int32(4 * q))
        # outputs at position + 1, position and position - 1
        var next = Array[F4, Q](fill=F4(0))
        var here = Array[F4, Q](fill=F4(0))
        comptime for step in range(RUN + 2):
            var ix = x0 + Int32(step - 1)
            var last = here.copy()
            here = next.copy()
            next = Array[F4, Q](fill=F4(0))
            if ix >= 0 and ix < Dn:
                comptime for kz in range(3):
                    var iz = oz + Int32(kz - 1)
                    if iz >= 0 and iz < Dn:
                        comptime for ky in range(3):
                            var iy = oy + Int32(ky - 1)
                            if iy >= 0 and iy < Dn:
                                var v = x[
                                    unsafe_offset=Int(
                                        base + (iz * Dn + iy) * Dn + ix
                                    )
                                ]
                                comptime row = (kz * 3 + ky) * 3 * CO
                                comptime for q in range(Q):
                                    comptime o = row + 4 * q
                                    comptime if step < RUN:
                                        next[q] += v * load4w(w, Int32(o))
                                    comptime if step > 0 and step < RUN + 1:
                                        here[q] += v * load4w(w, Int32(o + CO))
                                    comptime if step > 1:
                                        last[q] += v * load4w(
                                            w, Int32(o + 2 * CO)
                                        )
            comptime if step > 1:
                var at = (base + (oz * Dn + oy) * Dn + ix - 1) * Int32(CO)
                comptime for q in range(Q):
                    var value = last[q] + b[q]
                    store4s(y, at + Int32(4 * q), value)
                    sums[q] += value
                    squares[q] += value * value
    var slot = (bz * Int32(TY) + Int32(block_idx.y)) * Int32(TX) + Int32(
        block_idx.x
    )
    write_partials[CO, CO](sums, squares, partials, slot, 0)


def forward_kernel[
    CI: Int, CO: Int, D: Int, CH: Int
](
    y_in: SPtr,  # (N, D, D, D, CI)
    norm_in: F32Ptr,
    w: WPtr,  # (27, CI, CO)
    bias: F32Ptr,
    y: SPtr,  # out (N, D/2, D/2, D/2, CO)
    partials: F32Ptr,
):
    """Normalise and activate `y_in`, then convolve with stride 2.

    A thread computes CH channels of one output voxel.
    """
    comptime Q = CH // 4
    comptime QI = CI // 4
    comptime DO = D // 2
    comptime T = tiles_per_axis(DO)
    comptime Dn = Int32(D)
    comptime Dm = Int32(DO)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(T)
    var oz = (bz - patch * Int32(T)) * TILE + Int32(thread_idx.z)
    var oy = Int32(block_idx.y) * TILE + Int32(thread_idx.y)
    var bx = Int32(block_idx.x)
    var chunk = bx // Int32(T)
    var tx = bx - chunk * Int32(T)
    var ox = tx * TILE + Int32(thread_idx.x)
    var first = chunk * Int32(CH)
    var acc = Array[F4, Q](fill=F4(0))
    var squares = Array[F4, Q](fill=F4(0))
    var macc = Array[M4, Q](fill=M4(0))
    if ox < Dm and oy < Dm and oz < Dm:
        var scale = Array[F4, QI](fill=F4(0))
        var offset = Array[F4, QI](fill=F4(0))
        var field = patch * Int32(FIELDS * CI)
        comptime for i in range(QI):
            scale[i] = load4(norm_in, field + Int32(SCALE * CI + 4 * i))
            offset[i] = load4(norm_in, field + Int32(OFFSET * CI + 4 * i))
        comptime for q in range(Q):
            macc[q] = load4(bias, first + Int32(4 * q)).cast[MT]()
        var base = patch * Dn * Dn * Dn
        for tap in range(Int32(27)):
            var kz = tap // 9
            var ky = (tap // 3) % 3
            var kx = tap % 3
            var iz = 2 * oz + kz - 1
            var iy = 2 * oy + ky - 1
            var ix = 2 * ox + kx - 1
            if (
                iz >= 0
                and iy >= 0
                and ix >= 0
                and iz < Dn
                and iy < Dn
                and ix < Dn
            ):
                var at = (base + (iz * Dn + iy) * Dn + ix) * Int32(CI)
                var kernel = tap * Int32(CI * CO) + first
                comptime for i in range(QI):
                    var z = (
                        load4s(y_in, at + Int32(4 * i)) * scale[i] + offset[i]
                    )
                    var v = (z * sigmoid(z)).cast[MT]()
                    comptime for c in range(4):
                        comptime for q in range(Q):
                            macc[q] += v[c] * load4m(
                                w, kernel + Int32((4 * i + c) * CO + 4 * q)
                            )
        var voxel = ((patch * Dm + oz) * Dm + oy) * Dm + ox
        comptime for q in range(Q):
            acc[q] = macc[q].cast[DType.float32]()
            store4s(y, voxel * Int32(CO) + first + Int32(4 * q), acc[q])
            squares[q] = acc[q] * acc[q]
    var slot = (bz * Int32(T) + Int32(block_idx.y)) * Int32(T) + tx
    write_partials[CO, CH](acc, squares, partials, slot, first)


@always_inline
def group_sums[
    C: Int
](partials: F32Ptr, tiles: Int32, patch: Int32, group: Int32) -> SIMD[
    DType.float32, 2
]:
    """The two sums of a group, over the tiles of a patch."""
    comptime PER = C // GROUPS
    var a: Float32 = 0
    var b: Float32 = 0
    for tile in range(tiles):
        var at = ((patch * tiles + tile) * 2) * Int32(C) + group * Int32(PER)
        comptime for c in range(PER):
            a += partials[unsafe_offset=Int(at) + c]
            b += partials[unsafe_offset=Int(at) + C + c]
    return SIMD[DType.float32, 2](a, b)


def forward_norm_kernel[
    C: Int, D: Int, TILES: Int
](
    partials: F32Ptr,
    gamma_beta: F32Ptr,  # (2, C)
    norm: F32Ptr,  # out (N, FIELDS, C), fields SCALE to CENTER
):
    """One thread per patch (block) and group: the normalisation of a level."""
    comptime PER = C // GROUPS
    if thread_idx.x >= GROUPS:
        return
    var patch = Int32(block_idx.x)
    var group = Int32(thread_idx.x)
    var s = group_sums[C](partials, Int32(TILES), patch, group)
    comptime COUNT = Float32(D * D * D * PER)
    var mean = s[0] / COUNT
    var inv_s = (s[1] / COUNT - mean * mean + EPS) ** Float32(-0.5)
    var fields = Int(patch) * FIELDS * C
    comptime for c in range(PER):
        var ch = Int(group) * PER + c
        var gamma = gamma_beta[unsafe_offset=ch]
        var beta = gamma_beta[unsafe_offset=C + ch]
        norm[unsafe_offset=fields + SCALE * C + ch] = gamma * inv_s
        norm[unsafe_offset=fields + OFFSET * C + ch] = (
            beta - mean * inv_s * gamma
        )
        norm[unsafe_offset=fields + GAMMA * C + ch] = gamma
        norm[unsafe_offset=fields + INV_S * C + ch] = inv_s
        norm[unsafe_offset=fields + CENTER * C + ch] = -mean * inv_s


def backward_norm_kernel[
    C: Int, D: Int, TILES: Int
](partials: F32Ptr, norm: F32Ptr):
    """As `forward_norm_kernel`, for the fields of the normalisation's adjoint.
    """
    comptime PER = C // GROUPS
    if thread_idx.x >= GROUPS:
        return
    var patch = Int32(block_idx.x)
    var group = Int32(thread_idx.x)
    var s = group_sums[C](partials, Int32(TILES), patch, group)
    comptime COUNT = Float32(D * D * D * PER)
    var mean_g = s[0] / COUNT
    var mean_gn = s[1] / COUNT
    var fields = Int(patch) * FIELDS * C
    comptime for c in range(PER):
        var ch = Int(group) * PER + c
        var inv_s = norm[unsafe_offset=fields + INV_S * C + ch]
        var center = norm[unsafe_offset=fields + CENTER * C + ch]
        norm[unsafe_offset=fields + G_Y * C + ch] = -mean_gn * inv_s * inv_s
        norm[unsafe_offset=fields + G_1 * C + ch] = (
            -(mean_g + center * mean_gn) * inv_s
        )


struct Activation[CH: Int](Copyable, Movable):
    """The normalisation of CH channels, to take a gradient through SiLU and scale.
    """

    var fields: Array[F4, 5 * (Self.CH // 4)]

    @always_inline
    def __init__(out self, norm: F32Ptr, field: Int32, stride: Int32):
        self.fields = Array[F4, 5 * (Self.CH // 4)](fill=F4(0))
        comptime for f in range(5):
            comptime for q in range(Self.CH // 4):
                self.fields[f * (Self.CH // 4) + q] = load4(
                    norm, field + Int32(f) * stride + Int32(4 * q)
                )

    @always_inline
    def pull_back[
        q: Int
    ](self, gx: F4, y: F4, mut sum_g: F4, mut sum_gn: F4) -> F4:
        """Gradient at the normalised value, from `gx` at the activation."""
        comptime Q = Self.CH // 4
        var z = y * self.fields[SCALE * Q + q] + self.fields[OFFSET * Q + q]
        var p = sigmoid(z)
        var g = gx * self.fields[GAMMA * Q + q] * p * (1.0 + z * (1.0 - p))
        sum_g += g
        sum_gn += g * (
            y * self.fields[INV_S * Q + q] + self.fields[CENTER * Q + q]
        )
        return g


def backward_seed_kernel[
    C: Int, D: Int, CH: Int
](
    gx: F32Ptr,  # (N, D, D, D, C), the gradient at the block's output
    y: SPtr,
    norm: F32Ptr,
    g: SPtr,  # out (N, D, D, D, C)
    partials: F32Ptr,
):
    """The gradient at the last block's normalised values."""
    comptime Q = CH // 4
    comptime T = tiles_per_axis(D)
    comptime Dn = Int32(D)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(T)
    var iz = (bz - patch * Int32(T)) * TILE + Int32(thread_idx.z)
    var iy = Int32(block_idx.y) * TILE + Int32(thread_idx.y)
    var bx = Int32(block_idx.x)
    var chunk = bx // Int32(T)
    var tx = bx - chunk * Int32(T)
    var ix = tx * TILE + Int32(thread_idx.x)
    var first = chunk * Int32(CH)
    var a = Array[F4, Q](fill=F4(0))
    var b = Array[F4, Q](fill=F4(0))
    if ix < Dn and iy < Dn and iz < Dn:
        var act = Activation[CH](
            norm, patch * Int32(FIELDS * C) + first, Int32(C)
        )
        var at = (((patch * Dn + iz) * Dn + iy) * Dn + ix) * Int32(C) + first
        comptime for q in range(Q):
            var o = at + Int32(4 * q)
            store4s(
                g, o, act.pull_back[q](load4(gx, o), load4s(y, o), a[q], b[q])
            )
    var slot = (bz * Int32(T) + Int32(block_idx.y)) * Int32(T) + tx
    write_partials[C, CH](a, b, partials, slot, first)


def backward_kernel[
    CI: Int, CO: Int, D: Int, CH: Int
](
    g_out: SPtr,  # (N, D/2, D/2, D/2, CO)
    y_out: SPtr,
    norm_out: F32Ptr,
    wt: WPtr,  # (27, CO, CI)
    y_in: SPtr,  # (N, D, D, D, CI)
    norm_in: F32Ptr,
    g_in: SPtr,  # out (N, D, D, D, CI)
    partials: F32Ptr,
):
    """Adjoint of `forward_kernel`, down to the previous level's normalised values.

    A thread computes CH channels of a cell of 2^3 input voxels. The cell
    `(2o, 2o + 1)` only sees the outputs `o` and `o + 1`, on each axis: the even
    voxel through tap 1 of `o`, the odd one through tap 2 of `o` and tap 0 of
    `o + 1`. So the cell uses every tap once, from 8 outputs.
    """
    comptime Q = CH // 4
    comptime QO = CO // 4
    comptime DO = D // 2
    comptime T = tiles_per_axis(DO)
    comptime Dn = Int32(D)
    comptime Dm = Int32(DO)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(T)
    var oz = (bz - patch * Int32(T)) * TILE + Int32(thread_idx.z)
    var oy = Int32(block_idx.y) * TILE + Int32(thread_idx.y)
    var bx = Int32(block_idx.x)
    var chunk = bx // Int32(T)
    var tx = bx - chunk * Int32(T)
    var ox = tx * TILE + Int32(thread_idx.x)
    var first = chunk * Int32(CH)
    var a = Array[F4, Q](fill=F4(0))
    var b = Array[F4, Q](fill=F4(0))
    if ox < Dm and oy < Dm and oz < Dm:
        var acc = Array[M4, 8 * Q](fill=M4(0))
        var field = patch * Int32(FIELDS * CO)
        comptime for corner in range(8):
            comptime dz = corner // 4
            comptime dy = (corner // 2) % 2
            comptime dx = corner % 2
            var sz = oz + Int32(dz)
            var sy = oy + Int32(dy)
            var sx = ox + Int32(dx)
            if sz < Dm and sy < Dm and sx < Dm:
                var at = (((patch * Dm + sz) * Dm + sy) * Dm + sx) * Int32(CO)
                comptime for i in range(QO):
                    var o = at + Int32(4 * i)
                    var f = field + Int32(4 * i)
                    var vf = (
                        load4s(g_out, o) * load4(norm_out, f + Int32(INV_S * CO))
                        + load4s(y_out, o) * load4(norm_out, f + Int32(G_Y * CO))
                        + load4(norm_out, f + Int32(G_1 * CO))
                    )
                    var v = vf.cast[MT]()
                    comptime for voxel in range(8):
                        comptime pz = voxel // 4
                        comptime py = (voxel // 2) % 2
                        comptime px = voxel % 2
                        comptime if pz >= dz and py >= dy and px >= dx:
                            comptime kz = pz + 1 - 2 * dz
                            comptime ky = py + 1 - 2 * dy
                            comptime kx = px + 1 - 2 * dx
                            comptime tap = (kz * 3 + ky) * 3 + kx
                            comptime for c in range(4):
                                comptime for q in range(Q):
                                    acc[voxel * Q + q] += v[c] * load4m(
                                        wt,
                                        first
                                        + Int32(
                                            (tap * CO + 4 * i + c) * CI + 4 * q
                                        ),
                                    )
        var act = Activation[CH](
            norm_in, patch * Int32(FIELDS * CI) + first, Int32(CI)
        )
        comptime for voxel in range(8):
            var iz = 2 * oz + Int32(voxel // 4)
            var iy = 2 * oy + Int32((voxel // 2) % 2)
            var ix = 2 * ox + Int32(voxel % 2)
            var at = (((patch * Dn + iz) * Dn + iy) * Dn + ix) * Int32(
                CI
            ) + first
            comptime for q in range(Q):
                var o = at + Int32(4 * q)
                store4s(
                    g_in,
                    o,
                    act.pull_back[q](
                        acc[voxel * Q + q].cast[DType.float32](),
                        load4s(y_in, o),
                        a[q],
                        b[q],
                    ),
                )
    var slot = (bz * Int32(T) + Int32(block_idx.y)) * Int32(T) + tx
    write_partials[CI, CH](a, b, partials, slot, first)


def backward_first_kernel[
    CO: Int, D: Int, RUN: Int
](
    g_out: SPtr,  # (N, D, D, D, CO)
    y_out: SPtr,
    norm_out: F32Ptr,
    wt: WPtr,  # (27, CO, 1)
    gx: F32Ptr,  # out (N, D, D, D)
):
    """Adjoint of `forward_first_kernel`: the gradient at the network's input.

    A thread computes RUN voxels along x, walking as `forward_first_kernel` does.
    """
    comptime Q = CO // 4
    comptime TY = tiles_per_axis(D)
    comptime Dn = Int32(D)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(TY)
    var iz = (bz - patch * Int32(TY)) * TILE + Int32(thread_idx.z)
    var iy = Int32(block_idx.y) * TILE + Int32(thread_idx.y)
    var x0 = (Int32(block_idx.x) * TILE + Int32(thread_idx.x)) * Int32(RUN)
    if x0 >= Dn or iy >= Dn or iz >= Dn:
        return
    var field = patch * Int32(FIELDS * CO)
    var inv_s = Array[F4, Q](fill=F4(0))
    var g_y = Array[F4, Q](fill=F4(0))
    var g_1 = Array[F4, Q](fill=F4(0))
    comptime for q in range(Q):
        inv_s[q] = load4(norm_out, field + Int32(INV_S * CO + 4 * q))
        g_y[q] = load4(norm_out, field + Int32(G_Y * CO + 4 * q))
        g_1[q] = load4(norm_out, field + Int32(G_1 * CO + 4 * q))
    var base = patch * Dn * Dn * Dn
    var next: Float32 = 0
    var here: Float32 = 0
    comptime for step in range(RUN + 2):
        var sx = x0 + Int32(step - 1)
        var last = here
        here = next
        next = 0
        if sx >= 0 and sx < Dn:
            comptime for kz in range(3):
                var sz = iz - Int32(kz - 1)
                if sz >= 0 and sz < Dn:
                    comptime for ky in range(3):
                        var sy = iy - Int32(ky - 1)
                        if sy >= 0 and sy < Dn:
                            var at = (base + (sz * Dn + sy) * Dn + sx) * Int32(
                                CO
                            )
                            comptime row = (kz * 3 + ky) * 3 * CO
                            comptime for q in range(Q):
                                var o = at + Int32(4 * q)
                                var v = (
                                    load4s(g_out, o) * inv_s[q]
                                    + load4s(y_out, o) * g_y[q]
                                    + g_1[q]
                                )
                                comptime k = row + 4 * q
                                # input sx + 1 is seen by output sx through tap 2
                                comptime if step < RUN:
                                    next += (
                                        v * load4w(wt, Int32(k + 2 * CO))
                                    ).reduce_add()
                                comptime if step > 0 and step < RUN + 1:
                                    here += (
                                        v * load4w(wt, Int32(k + CO))
                                    ).reduce_add()
                                comptime if step > 1:
                                    last += (
                                        v * load4w(wt, Int32(k))
                                    ).reduce_add()
        comptime if step > 1:
            gx[unsafe_offset=Int(base + (iz * Dn + iy) * Dn + sx - 1)] = last
