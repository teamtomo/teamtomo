"""Several EER bitstreams decoded in lockstep on one CPU core.

Decoding one stream is a serial chain: where a code starts depends on the
length of the one before it, i.e. on its value. Each link is ~4 instructions
deep, so a single stream leaves a modern core, which can run 4-10 instructions
per cycle, mostly idle. Independent streams (other frames, or other bands of a
frame) have independent chains, so `LANES` of them advance together, one code
of each in turn, and the core runs their instructions in parallel. The lanes
are scalar registers and not SIMD ones on purpose: every lane needs its own
unaligned load and its own scattered add, and the SIMD version of this loop was
slower (Apple M4 Pro).

A lane runs `per_load` codes per round with no bounds check in between: it must
start a round at least `per_load` worst-case codes before the end of its stream
(`fast_end`) and of its pixels (`safe`). A lane that can't is finished by the
one-stream decoder of `decode.mojo`, which is exact at the ends, and takes
the next stream. When none is left, it idles on a stream of ones until the other
lanes are done: continuation codes, which add 0 to the pixels they reach.
"""

from std.bit import count_leading_zeros

from .decode import (
    NO_CODES,
    BytePtr,
    DecodeParams,
    I64Ptr,
    Stream,
    SubpixelMap,
    U32Ptr,
    decode_codes,
    index_frame,
)

comptime LANES = 6
comptime MIN_STREAMS = 3  # fewer streams are faster decoded one by one
comptime IDLE_BYTES = 256
comptime MAX_SUB = 6  # most sub-pixel bits (the size of the offset table)
comptime IDLE = -1  # the frame of an idle lane


@always_inline
def _load(addr: Int, bit: Int) -> UInt64:
    """The stream at address `addr` from `bit` on: 57 valid bits, then a marker.

    The marker is the top bit, which is set: as codes are shifted out, the
    number of leading zeros is the number of bits consumed (`_consumed`), so
    the lanes don't count them code by code.
    """
    return (
        BytePtr(unsafe_from_address=addr + (bit >> 3))
        .unsafe_bitcast[UInt64]()
        .unsafe_load[alignment=1]()
        >> UInt64(bit & 7)
    ) | (UInt64(1) << 63)


@always_inline
def _consumed(w: UInt64) -> Int:
    """Bits shifted out of a word since its `_load`."""
    return Int(count_leading_zeros(w))


@always_inline
def lanes_support(p: DecodeParams) -> Bool:
    """Whether the lanes read this code layout (all real EER files: 2 + 2)."""
    var sub = Int(p.horzbits + p.vertbits)
    return 1 <= sub <= MAX_SUB


def index_frames(
    data: BytePtr,
    frames: I64Ptr,
    j0: Int,
    j1: Int,
    p: DecodeParams,
    checkpoints: U32Ptr,
    status: I64Ptr,
):
    """`index_frame` of frames `j0` to `j1`, `LANES` at a time.

    A round may pass a band boundary: the lane's few codes of that round are
    then replayed, one by one, to find the checkpoint.
    """
    var n_bands = Int(p.n_bands)
    var band = Int(p.band)
    var s = Stream(data, frames, j0, p)
    var sb = s.sb
    var nb = s.nb
    var mask = s.mask
    var per_load = s.per_load
    var safe = Int(p.n_pixels) - per_load * (mask + 1)

    # events in a round that consumed `bits` bits
    var event_table = Array[Int, 64](fill=0)
    for n in range(per_load + 1):
        event_table[per_load * sb + n * s.sub] = n
    var events_of = event_table.unsafe_ptr()

    var ones = Array[UInt8, IDLE_BYTES](fill=0xFF)
    var ones_addr = Int(ones.unsafe_ptr())
    var idle_end = IDLE_BYTES * 8 - 128

    var frame = Array[Int, LANES](fill=IDLE)
    var addr = Array[Int, LANES](fill=ones_addr)
    var bit = Array[Int, LANES](fill=0)
    var pix = Array[Int, LANES](fill=0)
    var events = Array[Int, LANES](fill=0)
    var fast_end = Array[Int, LANES](fill=-1)  # every lane starts by a refill
    var k = Array[Int, LANES](fill=1)
    var boundary = Array[Int, LANES](fill=Int.max)
    var next_frame = j0
    var active = 0

    while True:
        comptime for a in range(LANES):
            while bit[a] > fast_end[a] or pix[a] > safe:
                if frame[a] != IDLE:
                    index_frame(
                        data,
                        frames,
                        frame[a],
                        p,
                        checkpoints,
                        status,
                        bit[a],
                        pix[a],
                        k[a],
                        events[a],
                    )
                    active -= 1
                bit[a] = 0
                pix[a] = 0
                if next_frame == j1:
                    frame[a] = IDLE
                    addr[a] = ones_addr
                    fast_end[a] = idle_end
                    boundary[a] = Int.max
                    break
                var st = Stream(data, frames, next_frame, p)
                var cp = checkpoints.unsafe_offset(
                    next_frame * (n_bands + 1) * 2
                )
                cp[unsafe_offset=0] = 0
                cp[unsafe_offset=1] = 0
                frame[a] = next_frame
                addr[a] = Int(st.fp)
                fast_end[a] = st.fast_end
                events[a] = 0
                k[a] = 1
                boundary[a] = band
                next_frame += 1
                active += 1
        if active == 0:
            break

        var bit0 = bit.copy()
        var pix0 = pix.copy()
        var w = Array[UInt64, LANES](fill=0)
        comptime for a in range(LANES):
            w[a] = _load(addr[a], bit[a])
        for _ in range(per_load):
            comptime for a in range(LANES):
                var skip = Int(w[a]) & mask
                w[a] >>= UInt64(nb if skip != mask else sb)
                pix[a] += skip
        comptime for a in range(LANES):
            # bits = codes * sb + events * sub; an event is also one pixel
            var bits = _consumed(w[a])
            var n = events_of[unsafe_offset=bits]
            bit[a] += bits
            pix[a] += n
            events[a] += n

        comptime for a in range(LANES):
            if pix[a] >= boundary[a]:
                var cp = checkpoints.unsafe_offset(frame[a] * (n_bands + 1) * 2)
                var b = bit0[a]
                var x = pix0[a]
                while b < bit[a]:
                    var skip = Int(_load(addr[a], b)) & mask
                    # if an event on the pixel before it led to the boundary,
                    # the code that passes it is the next round's first
                    while x + skip >= boundary[a]:
                        cp[unsafe_offset=2 * k[a]] = UInt32(b)
                        cp[unsafe_offset=2 * k[a] + 1] = UInt32(x)
                        k[a] += 1
                        boundary[a] += band
                    var is_event = skip != mask
                    b += nb if is_event else sb
                    x += skip + Int(is_event)

    # idle lanes read `ones` by address only: without this use, Mojo would end
    # its life (and reuse its memory) before the loop
    _ = ones^


def decode_bands[
    superres: Bool, dtype: DType
](
    data: BytePtr,
    frames: I64Ptr,
    j0: Int,
    j1: Int,
    k0: Int,
    k1: Int,
    p: DecodeParams,
    checkpoints: U32Ptr,
    dst: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
):
    """Add the events of bands `k0` to `k1` of frames `j0` to `j1` into `dst`.

    `dst` is the output region of these bands, which are whole sensor rows:
    pixels are counted from the first one of band `k0`. `LANES` (frame, band)
    pairs are decoded at a time, all frames of a band before the next band.
    """
    var n_bands = Int(p.n_bands)
    var band = Int(p.band)
    var first = k0 * band
    var n_pixels = min(k1 * band, Int(p.n_pixels)) - first
    var m = SubpixelMap(p)
    if (j1 - j0) * (k1 - k0) < MIN_STREAMS or not lanes_support(p):
        for k in range(k0, k1):
            for j in range(j0, j1):
                var cp = checkpoints.unsafe_offset((j * (n_bands + 1) + k) * 2)
                if cp[unsafe_offset=0] != NO_CODES:
                    decode_codes[superres, dtype](
                        Stream(data, frames, j, p),
                        Int(cp[unsafe_offset=0]),
                        Int(cp[unsafe_offset=1]) - first,
                        min((k + 1 - k0) * band, n_pixels),
                        m,
                        dst,
                    )
        return

    var s = Stream(data, frames, j0, p)
    var sb = s.sb
    var nb = s.nb
    var mask = s.mask
    var per_load = s.per_load
    var margin = per_load * (mask + 1)

    # `SubpixelMap.index`, with what depends on the sub-pixel bits in a table:
    # (row * vsize + v) * out_width + col * hsize + h
    #     = t * hsize + row * (vsize - 1) * out_width + (v * out_width + h)
    var sub_mask = (1 << s.sub) - 1
    var row_step = (m.vsize - 1) * m.out_width
    var table = Array[Int, 1 << MAX_SUB](fill=0)
    for at in range(1 << s.sub):
        table[at] = m.index(0, UInt64(at) << m.sb)
    var subpixel = table.unsafe_ptr()  # not bounds-checked

    var ones = Array[UInt8, IDLE_BYTES](fill=0xFF)
    var ones_addr = Int(ones.unsafe_ptr())
    var idle_end = IDLE_BYTES * 8 - 128
    # a checkpoint is at most `mask` pixels before its band. No real lane starts
    # a round before `idle_pix` or after `idle_safe`, so an idle one that stays
    # between them adds its 0s inside `dst`, too
    var idle_pix = -mask
    var idle_safe = n_pixels - margin

    var frame = Array[Int, LANES](fill=IDLE)
    var addr = Array[Int, LANES](fill=ones_addr)
    var bit = Array[Int, LANES](fill=0)
    var pix = Array[Int, LANES](fill=0)
    var fast_end = Array[Int, LANES](fill=-1)  # every lane starts by a refill
    var safe = Array[Int, LANES](fill=0)
    var next_frame = j0
    var next_band = k0
    var active = 0

    while True:
        comptime for a in range(LANES):
            while bit[a] > fast_end[a] or pix[a] > safe[a]:
                if frame[a] != IDLE:
                    decode_codes[superres, dtype](
                        Stream(data, frames, frame[a], p),
                        bit[a],
                        pix[a],
                        safe[a] + margin,
                        m,
                        dst,
                    )
                    active -= 1
                if next_frame == j1:
                    next_frame = j0
                    next_band += 1
                if next_band >= k1 or j0 == j1:
                    frame[a] = IDLE
                    addr[a] = ones_addr
                    bit[a] = 0
                    pix[a] = idle_pix
                    fast_end[a] = idle_end
                    safe[a] = idle_safe
                    break
                var cp = checkpoints.unsafe_offset(
                    (next_frame * (n_bands + 1) + next_band) * 2
                )
                if cp[unsafe_offset=0] == NO_CODES:
                    # nothing to decode: stay out of range, take the next one
                    frame[a] = IDLE
                    fast_end[a] = -1
                else:
                    var st = Stream(data, frames, next_frame, p)
                    frame[a] = next_frame
                    addr[a] = Int(st.fp)
                    bit[a] = Int(cp[unsafe_offset=0])
                    pix[a] = Int(cp[unsafe_offset=1]) - first
                    fast_end[a] = st.fast_end
                    safe[a] = (
                        min((next_band + 1 - k0) * band, n_pixels) - margin
                    )
                    active += 1
                next_frame += 1
        if active == 0:
            break

        var w = Array[UInt64, LANES](fill=0)
        comptime for a in range(LANES):
            w[a] = _load(addr[a], bit[a])
        for _ in range(per_load):
            comptime for a in range(LANES):
                var skip = Int(w[a]) & mask
                var is_event = skip != mask
                var t = pix[a] + skip
                var i = t
                comptime if superres:
                    var row = Int((UInt64(t) * m.magic) >> m.magic_shift)
                    var at = Int(w[a] >> m.sb) & sub_mask
                    i = (
                        t * m.hsize
                        + row * row_step
                        + subpixel[unsafe_offset=at]
                    )
                dst[unsafe_offset=i] += Scalar[dtype](Int(is_event))
                w[a] >>= UInt64(nb if is_event else sb)
                pix[a] = t + Int(is_event)
        comptime for a in range(LANES):
            bit[a] += _consumed(w[a])

    # idle lanes read `ones` by address only: without this use, Mojo would end
    # its life (and reuse its memory) before the loop
    _ = ones^
