"""The decoder on the CPU: both passes of `decode.mojo` over many frames.

Buffers, all laid out by the caller:

    data         uint8  the compressed frames, readable `PADDING` bytes past
                 the last one
    frames       int64  [n_frames, 2] byte offset in `data`, byte count
    group_starts int64  [n_groups + 1] group `g` is the sum of frames
                 `group_starts[g]` to `group_starts[g + 1]`
    checkpoints  uint32 [n_frames, n_bands + 1, 2] filled by `index_all`
    status       int64  [n_frames] filled by `index_all`: the event count, or a
                 negative error
    out          [n_groups, height * vsize, width * hsize]
"""

from std.math import ceildiv
from std.memory import unsafe_memset_zero
from std.sys import num_physical_cores

from max.algorithm import parallelize

from .decode import BytePtr, DecodeParams, I64Ptr, U32Ptr, index_frame
from .lanes import (
    LANES,
    MIN_STREAMS,
    decode_bands,
    index_frames,
    lanes_support,
)

# frames summed into 8-bit counts: a frame has at most one event per pixel
comptime MAX_U8_FRAMES = 255


@always_inline
def _flush[
    dtype: DType, add: Bool
](
    counts: BytePtr,
    dst: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
    n: Int,
):
    """`dst = counts`, or `dst += counts`, `n` pixels widened to `dtype`."""
    comptime W = 16
    var i = 0
    while i + W <= n:
        var v = counts.unsafe_offset(i).unsafe_load[width=W]().cast[dtype]()
        comptime if add:
            v += dst.unsafe_offset(i).unsafe_load[width=W]()
        dst.unsafe_offset(i).unsafe_store(v)
        i += W
    while i < n:
        var v = counts[unsafe_offset=i].cast[dtype]()
        comptime if add:
            v += dst[unsafe_offset=i]
        dst[unsafe_offset=i] = v
        i += 1


@always_inline
def _workers(p: DecodeParams, items: Int) -> Int:
    """Threads for `items` work items: at most one per physical core."""
    return max(1, min(Int(p.threads), num_physical_cores(), items))


def index_all(
    data: BytePtr, frames: I64Ptr, p: DecodeParams, cp: U32Ptr, status: I64Ptr
) -> Int:
    """Pass 1 over all frames; returns how many failed."""
    var n = Int(p.n_frames)

    var workers = _workers(p, n)
    var chunk = min(ceildiv(n, workers), LANES)
    var n_items = ceildiv(n, chunk)

    def item(
        i: Int,
    ) {imm data, imm frames, imm p, imm cp, imm status, imm chunk, imm n}:
        var j0 = i * chunk
        var j1 = min(j0 + chunk, n)
        if j1 - j0 < MIN_STREAMS or not lanes_support(p):
            for j in range(j0, j1):
                index_frame(data, frames, j, p, cp, status)
        else:
            index_frames(data, frames, j0, j1, p, cp, status)

    if workers == 1:
        for i in range(n_items):
            item(i)
    else:
        parallelize(item, n_items, workers)
    var failed = 0
    for j in range(n):
        if status[unsafe_offset=j] < 0:
            failed += 1
    return failed


def render_all[
    superres: Bool, dtype: DType
](
    data: BytePtr,
    frames: I64Ptr,
    group_starts: I64Ptr,
    p: DecodeParams,
    cp: U32Ptr,
    out0: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
):
    """Pass 2: one work item per (group, `per_item` bands)."""
    var n_bands = Int(p.n_bands)
    var n_groups = Int(p.n_groups)
    var workers = _workers(p, n_groups * n_bands)
    # bands per item: enough streams for the lanes, but >= 4 items per thread
    var frames_per_group = ceildiv(Int(p.n_frames), n_groups)
    var per_item = max(
        1,
        min(
            ceildiv(2 * LANES, frames_per_group),
            n_groups * n_bands // (4 * workers),
            n_bands,
        ),
    )
    var group_items = ceildiv(n_bands, per_item)
    var n_items = n_groups * group_items
    var plane = p.plane()
    var per_pixel = Int(p.hsize * p.vsize)
    var zero = p.zero_output != 0

    def item(
        i: Int,
    ) {
        imm n_bands,
        imm per_item,
        imm group_items,
        imm plane,
        imm per_pixel,
        imm zero,
        imm out0,
        imm group_starts,
        imm data,
        imm frames,
        imm p,
        imm cp,
    }:
        var g = i // group_items
        var k0 = (i - g * group_items) * per_item
        var k1 = min(k0 + per_item, n_bands)
        var dst = out0.unsafe_offset(g * plane)
        # the bands' region of the output: whole rows, so contiguous
        var first = k0 * Int(p.band)
        var n = (min(k1 * Int(p.band), Int(p.n_pixels)) - first) * per_pixel
        dst = dst.unsafe_offset(first * per_pixel)
        var j0 = Int(group_starts[unsafe_offset=g])
        var j1 = Int(group_starts[unsafe_offset=g + 1])
        comptime if dtype == DType.uint8:
            if zero:
                unsafe_memset_zero(dst, count=n)
            decode_bands[superres, dtype](
                data, frames, j0, j1, k0, k1, p, cp, dst
            )
        else:
            # count in 8 bits, a buffer that fits in L1, then widen (SIMD)
            var buffer = List[UInt8](unsafe_uninit_length=n)
            var counts = BytePtr(unsafe_from_address=Int(buffer.unsafe_ptr()))
            var overwrite = zero
            var j = j0
            while j < j1 or overwrite:
                var end = min(j + MAX_U8_FRAMES, j1)
                unsafe_memset_zero(counts, count=n)
                decode_bands[superres, DType.uint8](
                    data, frames, j, end, k0, k1, p, cp, counts
                )
                if overwrite:
                    _flush[dtype, add=False](counts, dst, n)
                else:
                    _flush[dtype, add=True](counts, dst, n)
                overwrite = False
                j = end
            _ = buffer^  # used by address only: keep it alive until here

    if workers == 1:
        for i in range(n_items):
            item(i)
    else:
        parallelize(item, n_items, workers)
