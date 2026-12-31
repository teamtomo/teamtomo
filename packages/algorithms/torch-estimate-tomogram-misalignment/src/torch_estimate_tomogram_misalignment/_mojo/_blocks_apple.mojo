"""The kernels of `_blocks.mojo` on Apple's 8x8 simdgroup matrix unit.

Same buffers, same results. Each threadgroup first writes the normalised (and
activated) inputs of its tile to threadgroup memory, each once, zeros outside the
patch; then its simdgroups multiply them, as 8 voxels x 8 channels, with 8 x 8
blocks of the weights.

A lane of a simdgroup holds two adjacent columns of one row of each 8x8 matrix.
"""

from std.math import exp
from std.memory import AddressSpace, stack_allocation

from max.gpu import barrier, block_idx, lane_id, thread_idx, warp_id
from max.gpu.compute.arch.mma_apple import _mma_apple_8x8

from _blocks import (
    CENTER,
    F32Ptr,
    F4,
    FIELDS,
    G_1,
    G_Y,
    GAMMA,
    INV_S,
    OFFSET,
    SCALE,
    SPtr,
    ST,
    WPtr,
    WT,
    load4,
    load4s,
    sigmoid,
)

comptime F2 = SIMD[DType.float32, 2]
comptime H = DType.float16
comptime H2 = SIMD[H, 2]
comptime LANES = 32

# (tile z, tile y and x, 8-voxel blocks and 8-channel blocks per simdgroup) of the
# kernels from and to each level's output, indexed by level; the threadgroup's
# simdgroups follow from them
comptime FORWARD_TZ: List[Int] = [0, 0, 4, 4, 2, 2, 2]
comptime FORWARD_TYX: List[Int] = [0, 0, 4, 4, 4, 2, 2]
comptime FORWARD_NM: List[Int] = [0, 0, 2, 2, 2, 1, 1]
comptime FORWARD_NC: List[Int] = [0, 0, 2, 4, 4, 2, 2]
comptime BACKWARD_T: List[Int] = [0, 0, 4, 4, 4, 2, 2]
comptime BACKWARD_NM: List[Int] = [0, 0, 2, 2, 2, 1, 1]
comptime BACKWARD_NC: List[Int] = [0, 0, 1, 2, 4, 2, 2]
# the first level's kernels
comptime FIRST_TILE = 8
comptime FIRST_SIMDGROUPS = 4


@always_inline
def lane_row(lane: Int32) -> Int32:
    return ((lane & 6) >> 1) + ((lane & 16) >> 2)


@always_inline
def lane_col(lane: Int32) -> Int32:
    return ((lane & 1) << 1) + ((lane & 8) >> 1)


@always_inline
def tiles(voxels: Int, tile: Int) -> Int:
    return (voxels + tile - 1) // tile


@always_inline
def load2(p: F32Ptr, i: Int32) -> F2:
    return p.unsafe_offset(Int(i)).unsafe_load[width=2]()


@always_inline
def load2w(p: WPtr, i: Int32) -> H2:
    return p.unsafe_offset(Int(i)).unsafe_load[width=2]()


@always_inline
def mma(mut acc: F2, a: SIMD, b: SIMD):
    var c = acc
    _mma_apple_8x8(acc, a, b, c)


def forward_first_apple[
    CO: Int, D: Int
](
    x: F32Ptr,  # (N, D, D, D)
    w: WPtr,  # (27, 1, CO)
    bias: F32Ptr,
    y: SPtr,  # out (N, D, D, D, CO)
    partials: F32Ptr,
):
    """Stride 1 convolution of one channel, on tiles of 8^3 voxels.

    The 27 taps are the inner dimension of the product, padded to 32, so the
    weights stay in registers.
    """
    comptime E = FIRST_TILE
    comptime HALO = E + 2
    comptime T = D // E
    comptime SGS = FIRST_SIMDGROUPS
    comptime Dn = Int32(D)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(T)
    var z0 = (bz - patch * Int32(T)) * E
    var y0 = Int32(block_idx.y) * E
    var x0 = Int32(block_idx.x) * E
    var base = patch * Dn * Dn * Dn
    var shared = stack_allocation[
        HALO * HALO * HALO, Float32, address_space=AddressSpace.shared
    ]()
    var t = Int32(thread_idx.x)
    for e in range(t, Int32(HALO * HALO * HALO), Int32(SGS * LANES)):
        var iz = z0 + e // (HALO * HALO) - 1
        var iy = y0 + (e // HALO) % HALO - 1
        var ix = x0 + e % HALO - 1
        var v: Float32 = 0
        if iz >= 0 and iy >= 0 and ix >= 0 and iz < Dn and iy < Dn and ix < Dn:
            v = x[unsafe_offset=Int(base + (iz * Dn + iy) * Dn + ix)]
        shared[unsafe_offset=Int(e)] = v
    barrier()

    var lane = Int32(lane_id())
    var sg = Int32(warp_id())
    var row = lane_row(lane)
    var col = lane_col(lane)
    comptime NC = CO // 8
    var weights = Array[F2, 4 * NC](fill=F2(0))
    var at = Array[Int32, 8](fill=0)
    var inside = Array[Float32, 8](fill=0)
    comptime for k in range(4):
        var tap = Int32(8 * k) + row
        if tap < 27:
            comptime for j in range(NC):
                weights[k * NC + j] = load2w(
                    w, tap * Int32(CO) + Int32(8 * j) + col
                ).cast[DType.float32]()
        comptime for e in range(2):
            var a = Int32(8 * k + e) + col
            if a < 27:
                at[2 * k + e] = ((a // 9) * Int32(HALO) + (a // 3) % 3) * Int32(
                    HALO
                ) + a % 3
                inside[2 * k + e] = 1
    var b = Array[F2, NC](fill=F2(0))
    comptime for j in range(NC):
        b[j] = load2(bias, Int32(8 * j) + col)
    var sums = Array[F2, NC](fill=F2(0))
    var squares = Array[F2, NC](fill=F2(0))
    for run in range(sg * Int32(E * E // SGS), (sg + 1) * Int32(E * E // SGS)):
        var vz = run // E
        var vy = run % E
        var corner = (vz * HALO + vy) * HALO + row
        var acc = b.copy()
        comptime for k in range(4):
            var a = F2(
                shared[unsafe_offset=Int(corner + at[2 * k])] * inside[2 * k],
                shared[unsafe_offset=Int(corner + at[2 * k + 1])]
                * inside[2 * k + 1],
            )
            comptime for j in range(NC):
                mma(acc[j], a, weights[k * NC + j])
        var o = (base + ((z0 + vz) * Dn + y0 + vy) * Dn + x0 + row) * Int32(
            CO
        ) + col
        comptime for j in range(NC):
            y.unsafe_offset(Int(o) + 8 * j).unsafe_store(acc[j].cast[ST]())
            sums[j] += acc[j]
            squares[j] += acc[j] * acc[j]
    barrier()
    var slot = (bz * Int32(T) + Int32(block_idx.y)) * Int32(T) + Int32(
        block_idx.x
    )
    write_partials_apple[CO, NC, SGS, 1](sums, squares, shared, partials, slot)


@always_inline
def write_partials_apple[
    C: Int, NC: Int, GV: Int, GC: Int
](
    a: Array[F2, NC],
    b: Array[F2, NC],
    shared: Pointer[
        Float32, UntrackedOrigin[mut=True], address_space=AddressSpace.shared
    ],
    partials: F32Ptr,
    slot: Int32,
):
    """Sum the lanes' (a, b) over the threadgroup, into this tile's slot.

    Simdgroup `m * GC + n` holds channels `8 NC n` to `8 NC (n + 1)`.
    """
    comptime ROWS = 8 * GV
    var lane = Int32(lane_id())
    var sg = Int32(warp_id())
    var row = lane_row(lane) + 8 * (sg // Int32(GC))
    var col = lane_col(lane) + Int32(8 * NC) * (sg % Int32(GC))
    comptime for j in range(NC):
        comptime for e in range(2):
            var ch = col + Int32(8 * j + e)
            shared[unsafe_offset=Int(ch * Int32(ROWS) + row)] = a[j][e]
            shared[unsafe_offset=Int((ch + Int32(C)) * Int32(ROWS) + row)] = b[
                j
            ][e]
    barrier()
    var t = Int32(thread_idx.x)
    if t < Int32(2 * C):
        var total: Float32 = 0
        comptime for i in range(ROWS):
            total += shared[unsafe_offset=Int(t) * ROWS + i]
        partials[unsafe_offset=Int(slot * Int32(2 * C) + t)] = total


def forward_apple[
    CI: Int,
    CO: Int,
    D: Int,
    TZ: Int,
    TYX: Int,
    NM: Int,
    NC: Int,
](
    y_in: SPtr,  # (N, D, D, D, CI)
    norm_in: F32Ptr,
    w: WPtr,  # (27, CI, CO)
    bias: F32Ptr,
    y: SPtr,  # out (N, D/2, D/2, D/2, CO)
    partials: F32Ptr,
):
    """Normalise and activate `y_in`, then convolve with stride 2.

    A threadgroup computes (TZ, TY, TX) output voxels, a simdgroup 8 NM of them
    times 8 NC channels.
    """
    comptime DO = D // 2
    comptime Dn = Int32(D)
    comptime Dm = Int32(DO)
    comptime TY = TYX
    comptime TX = TYX
    comptime GV = TZ * TY * TX // (8 * NM)
    comptime GC = CO // (8 * NC)
    comptime THREADS = GV * GC * LANES
    comptime HZ = 2 * TZ + 1
    comptime HY = 2 * TY + 1
    comptime HX = 2 * TX + 1
    comptime Q = CI // 4
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(tiles(DO, TZ))
    var z0 = (bz - patch * Int32(tiles(DO, TZ))) * Int32(TZ)
    var y0 = Int32(block_idx.y) * Int32(TY)
    var x0 = Int32(block_idx.x) * Int32(TX)
    # activations as float16, then the sums as float32
    comptime ACTIVATIONS = HZ * HY * HX * CI
    comptime SUMS = 2 * CO * 8 * GV
    var stats = stack_allocation[
        max((ACTIVATIONS + 1) // 2, SUMS),
        Float32,
        address_space=AddressSpace.shared,
    ]()
    var shared = stats.unsafe_bitcast[Scalar[H]]()
    var t = Int32(thread_idx.x)
    var field = patch * Int32(FIELDS * CI)
    var scale = Array[F4, Q](fill=F4(0))
    var offset = Array[F4, Q](fill=F4(0))
    comptime for q in range(Q):
        scale[q] = load4(norm_in, field + Int32(SCALE * CI + 4 * q))
        offset[q] = load4(norm_in, field + Int32(OFFSET * CI + 4 * q))
    var base = patch * Dn * Dn * Dn
    for e in range(t, Int32(HZ * HY * HX), Int32(THREADS)):
        var iz = 2 * z0 + e // Int32(HY * HX) - 1
        var iy = 2 * y0 + (e // Int32(HX)) % Int32(HY) - 1
        var ix = 2 * x0 + e % Int32(HX) - 1
        var inside = (
            iz >= 0 and iy >= 0 and ix >= 0 and iz < Dn and iy < Dn and ix < Dn
        )
        var at = (base + (iz * Dn + iy) * Dn + ix) * Int32(CI)
        comptime for q in range(Q):
            var v = F4(0)
            if inside:
                var z = load4s(y_in, at + Int32(4 * q)) * scale[q] + offset[q]
                v = z * sigmoid(z)
            shared.unsafe_offset(Int(e) * CI + 4 * q).unsafe_store(v.cast[H]())
    barrier()

    var lane = Int32(lane_id())
    var sg = Int32(warp_id())
    var row = lane_row(lane)
    var col = lane_col(lane)
    var pm = sg // Int32(GC)
    var first = (sg % Int32(GC)) * Int32(8 * NC)
    var acc = Array[F2, NM * NC](fill=F2(0))
    var corner = Array[Int32, NM](fill=0)
    var out = Array[Int32, NM](fill=0)
    var valid = Array[Bool, NM](fill=False)
    comptime for m in range(NM):
        var v = (pm * Int32(NM) + Int32(m)) * 8 + row
        var vz = v // Int32(TY * TX)
        var vy = (v // Int32(TX)) % Int32(TY)
        var vx = v % Int32(TX)
        corner[m] = (
            (2 * vz * Int32(HY) + 2 * vy) * Int32(HX) + 2 * vx
        ) * Int32(CI) + col
        var oz = z0 + vz
        var oy = y0 + vy
        var ox = x0 + vx
        valid[m] = oz < Dm and oy < Dm and ox < Dm
        out[m] = (
            (((patch * Dm + oz) * Dm + oy) * Dm + ox) * Int32(CO) + first + col
        )
        comptime for j in range(NC):
            acc[m * NC + j] = load2(bias, first + Int32(8 * j) + col)
    for tap in range(Int32(27)):
        var step = (
            ((tap // 9) * Int32(HY) + (tap // 3) % 3) * Int32(HX) + tap % 3
        ) * Int32(CI)
        var kernel = (tap * Int32(CI) + row) * Int32(CO) + first + col
        comptime for i in range(CI // 8):
            var bs = Array[H2, NC](fill=H2(0))
            comptime for j in range(NC):
                bs[j] = load2w(w, kernel + Int32(8 * i * CO + 8 * j))
            comptime for m in range(NM):
                var a = shared.unsafe_offset(
                    Int(corner[m] + step + Int32(8 * i))
                ).unsafe_load[width=2]()
                comptime for j in range(NC):
                    mma(acc[m * NC + j], a, bs[j])
    var sums = Array[F2, NC](fill=F2(0))
    var squares = Array[F2, NC](fill=F2(0))
    comptime for m in range(NM):
        if valid[m]:
            comptime for j in range(NC):
                var v = acc[m * NC + j]
                y.unsafe_offset(Int(out[m]) + 8 * j).unsafe_store(v.cast[ST]())
                sums[j] += v
                squares[j] += v * v
    barrier()
    var slot = (bz * Int32(tiles(DO, TY)) + Int32(block_idx.y)) * Int32(
        tiles(DO, TX)
    ) + Int32(block_idx.x)
    write_partials_apple[CO, NC, GV, GC](sums, squares, stats, partials, slot)


def backward_apple[
    CI: Int, CO: Int, D: Int, T: Int, NM: Int, NC: Int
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
    """Adjoint of `forward_apple`, down to the previous level's normalised values.

    A threadgroup computes T^3 cells of 2^3 input voxels. The cell
    `(2o, 2o + 1)` only sees the outputs `o` and `o + 1`, on each axis: the even
    voxel through tap 1 of `o`, the odd one through tap 2 of `o` and tap 0 of
    `o + 1`. Voxels at the same place in their cell use the same taps, so they
    are the rows of one product.
    """
    comptime DO = D // 2
    comptime Dn = Int32(D)
    comptime Dm = Int32(DO)
    comptime CELLS = T * T * T
    comptime GV = CELLS // (8 * NM)
    comptime GC = CI // (8 * NC)
    comptime THREADS = GV * GC * LANES
    comptime HT = T + 1
    comptime Q = CO // 4
    comptime NT = tiles(DO, T)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(NT)
    var z0 = (bz - patch * Int32(NT)) * Int32(T)
    var y0 = Int32(block_idx.y) * Int32(T)
    var x0 = Int32(block_idx.x) * Int32(T)
    comptime GRADIENTS = HT * HT * HT * CO
    comptime SUMS = 2 * CI * 8 * GV
    var stats = stack_allocation[
        max((GRADIENTS + 1) // 2, SUMS),
        Float32,
        address_space=AddressSpace.shared,
    ]()
    var shared = stats.unsafe_bitcast[Scalar[H]]()
    var t = Int32(thread_idx.x)
    var field = patch * Int32(FIELDS * CO)
    for e in range(t, Int32(HT * HT * HT), Int32(THREADS)):
        var sz = z0 + e // Int32(HT * HT)
        var sy = y0 + (e // Int32(HT)) % Int32(HT)
        var sx = x0 + e % Int32(HT)
        var inside = sz < Dm and sy < Dm and sx < Dm
        var at = (((patch * Dm + sz) * Dm + sy) * Dm + sx) * Int32(CO)
        comptime for q in range(Q):
            var v = F4(0)
            if inside:
                var o = at + Int32(4 * q)
                var f = field + Int32(4 * q)
                v = (
                    load4s(g_out, o) * load4(norm_out, f + Int32(INV_S * CO))
                    + load4s(y_out, o) * load4(norm_out, f + Int32(G_Y * CO))
                    + load4(norm_out, f + Int32(G_1 * CO))
                )
            shared.unsafe_offset(Int(e) * CO + 4 * q).unsafe_store(v.cast[H]())
    barrier()

    var lane = Int32(lane_id())
    var sg = Int32(warp_id())
    var row = lane_row(lane)
    var col = lane_col(lane)
    var pm = sg // Int32(GC)
    var first = (sg % Int32(GC)) * Int32(8 * NC)
    var corner = Array[Int32, NM](fill=0)
    var out = Array[Int32, NM](fill=0)
    var valid = Array[Bool, NM](fill=False)
    comptime for m in range(NM):
        var v = (pm * Int32(NM) + Int32(m)) * 8 + row
        var vz = v // Int32(T * T)
        var vy = (v // Int32(T)) % Int32(T)
        var vx = v % Int32(T)
        corner[m] = ((vz * Int32(HT) + vy) * Int32(HT) + vx) * Int32(CO) + col
        var oz = z0 + vz
        var oy = y0 + vy
        var ox = x0 + vx
        valid[m] = oz < Dm and oy < Dm and ox < Dm
        out[m] = (
            (((patch * Dn + 2 * oz) * Dn + 2 * oy) * Dn + 2 * ox) * Int32(CI)
            + first
            + col
        )
    var fields = Array[F2, 5 * NC](fill=F2(0))
    comptime for f in range(5):
        comptime for j in range(NC):
            fields[f * NC + j] = load2(
                norm_in,
                patch * Int32(FIELDS * CI)
                + Int32(f * CI + 8 * j)
                + first
                + col,
            )
    var sums = Array[F2, NC](fill=F2(0))
    var sums_n = Array[F2, NC](fill=F2(0))
    comptime for voxel in range(8):
        comptime pz = voxel // 4
        comptime py = (voxel // 2) % 2
        comptime px = voxel % 2
        var acc = Array[F2, NM * NC](fill=F2(0))
        comptime for d in range(8):
            comptime dz = d // 4
            comptime dy = (d // 2) % 2
            comptime dx = d % 2
            comptime if dz <= pz and dy <= py and dx <= px:
                comptime tap = (
                    (pz + 1 - 2 * dz) * 3 + py + 1 - 2 * dy
                ) * 3 + px + 1 - 2 * dx
                comptime step = ((dz * HT + dy) * HT + dx) * CO
                for i in range(Int32(CO // 8)):
                    var kernel = (
                        (Int32(tap * CO) + 8 * i + row) * Int32(CI)
                        + first
                        + col
                    )
                    var bs = Array[H2, NC](fill=H2(0))
                    comptime for j in range(NC):
                        bs[j] = load2w(wt, kernel + Int32(8 * j))
                    comptime for m in range(NM):
                        var a = shared.unsafe_offset(
                            Int(corner[m] + Int32(step) + 8 * i)
                        ).unsafe_load[width=2]()
                        comptime for j in range(NC):
                            mma(acc[m * NC + j], a, bs[j])
        comptime shift = ((pz * D + py) * D + px) * CI
        comptime for m in range(NM):
            if valid[m]:
                comptime for j in range(NC):
                    var o = Int(out[m]) + shift + 8 * j
                    var yv = (
                        y_in.unsafe_offset(o)
                        .unsafe_load[width=2]()
                        .cast[DType.float32]()
                    )
                    var z = (
                        yv * fields[SCALE * NC + j] + fields[OFFSET * NC + j]
                    )
                    var p = 1.0 / (1.0 + exp(-z))
                    var g = (
                        acc[m * NC + j]
                        * fields[GAMMA * NC + j]
                        * p
                        * (1.0 + z * (1.0 - p))
                    )
                    g_in.unsafe_offset(o).unsafe_store(g.cast[ST]())
                    sums[j] += g
                    sums_n[j] += g * (
                        yv * fields[INV_S * NC + j] + fields[CENTER * NC + j]
                    )
    barrier()
    var slot = (bz * Int32(NT) + Int32(block_idx.y)) * Int32(NT) + Int32(
        block_idx.x
    )
    write_partials_apple[CI, NC, GV, GC](sums, sums_n, stats, partials, slot)


def backward_first_apple[
    CO: Int, D: Int
](
    g_out: SPtr,  # (N, D, D, D, CO)
    y_out: SPtr,
    norm_out: F32Ptr,
    wt: WPtr,  # (27, CO, 1)
    gx: F32Ptr,  # out (N, D, D, D)
):
    """Adjoint of `forward_first_apple`: the gradient at the network's input.

    With one output channel, the product's axes are x (rows) and y (columns): the
    weights are a banded matrix from (position along x, channel) to x.
    """
    comptime E = FIRST_TILE
    comptime HALO = E + 2
    comptime T = D // E
    comptime SGS = FIRST_SIMDGROUPS
    comptime Q = CO // 4
    comptime Dn = Int32(D)
    var bz = Int32(block_idx.z)
    var patch = bz // Int32(T)
    var z0 = (bz - patch * Int32(T)) * E
    var y0 = Int32(block_idx.y) * E
    var x0 = Int32(block_idx.x) * E
    var base = patch * Dn * Dn * Dn
    var shared = stack_allocation[
        HALO * HALO * HALO * CO, Scalar[H], address_space=AddressSpace.shared
    ]()
    var t = Int32(thread_idx.x)
    var field = patch * Int32(FIELDS * CO)
    var inv_s = Array[F4, Q](fill=F4(0))
    var g_y = Array[F4, Q](fill=F4(0))
    var g_1 = Array[F4, Q](fill=F4(0))
    comptime for q in range(Q):
        inv_s[q] = load4(norm_out, field + Int32(INV_S * CO + 4 * q))
        g_y[q] = load4(norm_out, field + Int32(G_Y * CO + 4 * q))
        g_1[q] = load4(norm_out, field + Int32(G_1 * CO + 4 * q))
    for e in range(t, Int32(HALO * HALO * HALO), Int32(SGS * LANES)):
        var iz = z0 + e // (HALO * HALO) - 1
        var iy = y0 + (e // HALO) % HALO - 1
        var ix = x0 + e % HALO - 1
        var inside = (
            iz >= 0 and iy >= 0 and ix >= 0 and iz < Dn and iy < Dn and ix < Dn
        )
        var at = (base + (iz * Dn + iy) * Dn + ix) * Int32(CO)
        comptime for q in range(Q):
            var v = F4(0)
            if inside:
                var o = at + Int32(4 * q)
                v = (
                    load4s(g_out, o) * inv_s[q]
                    + load4s(y_out, o) * g_y[q]
                    + g_1[q]
                )
            shared.unsafe_offset(Int(e) * CO + 4 * q).unsafe_store(v.cast[H]())
    barrier()

    var lane = Int32(lane_id())
    var sg = Int32(warp_id())
    var row = lane_row(lane)
    var col = lane_col(lane)
    for vz in range(sg * 2, sg * 2 + 2):
        var acc = F2(0)
        comptime for zy in range(9):
            comptime kz = zy // 3
            comptime ky = zy % 3
            var w0 = load2w(wt, Int32(3 * zy * CO) + col)
            var w1 = load2w(wt, Int32((3 * zy + 1) * CO) + col)
            var w2 = load2w(wt, Int32((3 * zy + 2) * CO) + col)
            # rows of the tile seen through this tap, at channel `row`
            var line = (
                (vz + Int32(2 - kz)) * HALO + col + Int32(2 - ky)
            ) * Int32(HALO * CO) + row
            comptime for sx in range(HALO):
                # x = row reads the halo's sx = row + 1 - (kx - 1)
                var kx = row + 2 - Int32(sx)
                var a = H2(0)
                if kx == 0:
                    a = w0
                if kx == 1:
                    a = w1
                if kx == 2:
                    a = w2
                var at = Int(line) + sx * CO
                var b = H2(
                    shared[unsafe_offset=at],
                    shared[unsafe_offset=at + HALO * CO],
                )
                mma(acc, a, b)
        var o = base + ((z0 + vz) * Dn + y0 + col) * Dn + x0 + row
        gx[unsafe_offset=Int(o)] = acc[0]
        gx[unsafe_offset=Int(o + Dn)] = acc[1]
