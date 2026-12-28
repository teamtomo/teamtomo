"""EER bitstream decoding, shared by the CPU and GPU kernels.

Format (EER documentation 3.0, section 4; tifffile / imagecodecs): a frame is
a little-endian bitstream, least significant bit first, of fixed-length codes.
Each code starts with a `skipbits` run length `skip`: the number of pixels
without an event before the next one. `skip == 2**skipbits - 1` (all ones) only
advances that many pixels and the code ends there. Otherwise an event follows,
on the pixel reached, and the code carries its sub-pixel position: `horzbits`
then `vertbits` bits, each stored XORed with its own bit count. The pixel after
an event is the next one counted. A frame ends when a run reaches the last
pixel exactly, or when fewer than `skipbits + horzbits + vertbits` bits remain.
These semantics -- including those of the end of a frame -- are the ones of
imagecodecs' `eer_decode`, which the decoder here must match bit for bit.

Rendering at super-resolution keeps the top `log2(factor)` bits of each
sub-pixel position: an event on sensor pixel (row, col) with sub-pixel (h, v)
lands on output pixel (row * vsize + (v >> vshift), col * hsize + (h >> hshift)).

Two passes, both parallel without atomics (see `eer_cpu.mojo`):

1. `index_frame` parses a whole frame once and records a *checkpoint* -- the
   decoder state (bit position, pixel) -- at every band boundary, i.e. every
   `band` sensor pixels. It also counts the events and validates the frame.
2. `decode_band` restarts a frame's decoder at a checkpoint and decodes just
   that band, adding each event into the output (on the CPU, into 8-bit counts
   that are then widened into it). Work items are (group, band)
   pairs: an item decodes its band of every frame of its group into its own
   region of the output, which stays in cache while the frames are summed.

The CPU runs both passes on several bitstreams at once (`eer_lanes.mojo`).
"""

from std.atomic import Atomic, Ordering
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer
from std.python import PythonObject
from std.sys.info import is_gpu

comptime BytePtr = Pointer[UInt8, UntrackedOrigin[mut=True]]
comptime I64Ptr = Pointer[Int64, UntrackedOrigin[mut=True]]
comptime U32Ptr = Pointer[UInt32, UntrackedOrigin[mut=True]]

# frame status (per-frame result of the index pass): >= 0 is the event count
comptime ERR_OVERRUN: Int64 = -1  # a run passes the end of the frame

# checkpoint bit position meaning "the frame has no codes left"
comptime NO_CODES: UInt32 = 0xFFFFFFFF

# output dtypes (`EerParams.out_dtype`). Counts are added straight into the
# output, so only dtypes that hold them exactly (or wrap, as the reference's
# integer conversion does) are here; others are rendered as int32 and converted.
comptime OUT_U8 = 0
comptime OUT_I16 = 1  # also uint16: +1 is the same bits either way
comptime OUT_I32 = 2
comptime OUT_F32 = 4


@fieldwise_init
struct EerParams(Copyable, DevicePassable, Movable):
    """Scalar parameters of a decode, read once from the Python NamedTuple.

    Fixed-width fields, so that the same struct is a GPU kernel argument.
    `n_pixels` is the sensor pixels per frame (`height * width`); `hsize` /
    `vsize` are the super-resolution factors and `hshift` / `vshift` the
    sub-pixel bits dropped to reach them. `band` is the sensor pixels per band
    (a multiple of `width`, or on the GPU a divisor too), `n_bands = ceil(n_pixels / band)`.
    """

    comptime device_type = Self

    var n_frames: Int64
    var n_groups: Int64
    var width: Int64
    var n_pixels: Int64
    var skipbits: Int64
    var horzbits: Int64
    var vertbits: Int64
    var hshift: Int64
    var vshift: Int64
    var hsize: Int64
    var vsize: Int64
    var band: Int64
    var n_bands: Int64
    var out_dtype: Int64
    var zero_output: Int64
    var threads: Int64

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "EerParams"

    @always_inline
    def superres(self) -> Bool:
        return self.hsize > 1 or self.vsize > 1

    @always_inline
    def out_width(self) -> Int:
        return Int(self.width * self.hsize)

    @always_inline
    def plane(self) -> Int:
        """Output pixels per group."""
        return Int(self.n_pixels * self.hsize * self.vsize)


def read_params(p: PythonObject) raises -> EerParams:
    """`EerParams` from the Python `EerParams` NamedTuple (read by name)."""
    return EerParams(
        n_frames=Int64(Int(py=p.n_frames)),
        n_groups=Int64(Int(py=p.n_groups)),
        width=Int64(Int(py=p.width)),
        n_pixels=Int64(Int(py=p.n_pixels)),
        skipbits=Int64(Int(py=p.skipbits)),
        horzbits=Int64(Int(py=p.horzbits)),
        vertbits=Int64(Int(py=p.vertbits)),
        hshift=Int64(Int(py=p.hshift)),
        vshift=Int64(Int(py=p.vshift)),
        hsize=Int64(Int(py=p.hsize)),
        vsize=Int64(Int(py=p.vsize)),
        band=Int64(Int(py=p.band)),
        n_bands=Int64(Int(py=p.n_bands)),
        out_dtype=Int64(Int(py=p.out_dtype)),
        zero_output=Int64(Int(py=p.zero_output)),
        threads=Int64(Int(py=p.threads)),
    )


@always_inline
def _peek(s: Stream, bit: Int) -> UInt64:
    """The stream from `bit` on, in the low bits (`peek_bits()` valid bits).

    CPU: one unaligned 8-byte load. GPU: the two aligned 32-bit words holding
    the bit (indexed from the 4-byte aligned start of the buffer), as
    unaligned wide loads are not portable there. Either may read up to 8 bytes
    past the frame; the caller pads the buffer.
    """
    comptime if is_gpu():
        var at = s.bit0 + bit
        var wi = at >> 5
        var w = UInt64(s.words[unsafe_offset=wi]) | (
            UInt64(s.words[unsafe_offset=wi + 1]) << 32
        )
        return w >> UInt64(at & 31)
    else:
        return s.fp.unsafe_offset(bit >> 3).unsafe_bitcast[
            UInt64
        ]().unsafe_load[alignment=1]() >> UInt64(bit & 7)


@always_inline
def peek_bits() -> Int:
    """Valid bits `_peek` returns: 64 - 7 on CPU, 64 - 31 on GPU."""
    comptime if is_gpu():
        return 33
    else:
        return 57


struct Stream(Copyable, Movable):
    """One frame's bitstream and the code layout (all runtime constants)."""

    var fp: BytePtr  # the frame's first byte
    var words: U32Ptr  # the buffer, as 32-bit words (GPU)
    var bit0: Int  # the frame's first bit, in the buffer (GPU)
    var srcbits: Int  # the last bit a code may start at
    var sb: Int  # run-length bits
    var sub: Int  # sub-pixel bits (horizontal + vertical)
    var nb: Int  # bits of an event code
    var mask: Int  # the run length of a continuation code (all ones)
    var per_load: Int  # codes decoded from one `_peek`
    var fast_end: Int  # `per_load` codes all start <= srcbits below this

    @always_inline
    def __init__(out self, data: BytePtr, frames: I64Ptr, j: Int, p: EerParams):
        var off = Int(frames[unsafe_offset=2 * j])
        self.fp = data.unsafe_offset(off)
        self.words = data.unsafe_bitcast[UInt32]()
        self.bit0 = off * 8
        self.sb = Int(p.skipbits)
        self.sub = Int(p.horzbits) + Int(p.vertbits)
        self.nb = self.sb + self.sub
        self.mask = (1 << self.sb) - 1
        self.srcbits = Int(frames[unsafe_offset=2 * j + 1]) * 8 - self.nb
        self.per_load = peek_bits() // self.nb
        self.fast_end = self.srcbits - (self.per_load - 1) * self.nb


@always_inline
def _fastdiv_magic(d: Int) -> Tuple[UInt64, UInt64]:
    """(m, s) with `n // d == (n * m) >> s` for `0 <= n < 2**31`."""
    var lg = 0
    while (1 << lg) < d:
        lg += 1
    var s = 32 + lg
    var m = ((UInt64(1) << UInt64(s)) + UInt64(d - 1)) // UInt64(d)
    return (m, UInt64(s))


struct SubpixelMap(Copyable, Movable):
    """The output pixel of a code's event, at super-resolution."""

    var width: Int
    var magic: UInt64
    var magic_shift: UInt64
    var sb: UInt64
    var vpos: UInt64  # the vertical sub-pixel bits' position in a code
    var hmask: UInt64
    var vmask: UInt64
    var hxor: UInt64
    var vxor: UInt64
    var hshift: UInt64
    var vshift: UInt64
    var hsize: Int
    var vsize: Int
    var out_width: Int

    @always_inline
    def __init__(out self, p: EerParams):
        self.width = Int(p.width)
        var magic = _fastdiv_magic(self.width)
        self.magic = magic[0]
        self.magic_shift = magic[1]
        self.sb = UInt64(p.skipbits)
        self.vpos = UInt64(p.skipbits + p.horzbits)
        self.hmask = (UInt64(1) << UInt64(p.horzbits)) - 1
        self.vmask = (UInt64(1) << UInt64(p.vertbits)) - 1
        self.hxor = UInt64(p.horzbits)
        self.vxor = UInt64(p.vertbits)
        self.hshift = UInt64(p.hshift)
        self.vshift = UInt64(p.vshift)
        self.hsize = Int(p.hsize)
        self.vsize = Int(p.vsize)
        self.out_width = self.width * self.hsize

    @always_inline
    def index(self, t: Int, w: UInt64) -> Int:
        """Output index of sensor pixel `t`, reached by the code in `w`."""
        var row = Int((UInt64(t) * self.magic) >> self.magic_shift)
        var col = t - row * self.width
        var h = Int((((w >> self.sb) & self.hmask) ^ self.hxor) >> self.hshift)
        var v = Int(
            (((w >> self.vpos) & self.vmask) ^ self.vxor) >> self.vshift
        )
        return (row * self.vsize + v) * self.out_width + col * self.hsize + h


def index_frame(
    data: BytePtr,
    frames: I64Ptr,
    j: Int,
    p: EerParams,
    checkpoints: U32Ptr,
    status: I64Ptr,
    start_bit: Int = 0,
    start_pix: Int = 0,
    start_k: Int = 1,
    start_events: Int = 0,
):
    """Parse frame `j` once: its checkpoints, event count / error status.

    Checkpoint `k` (of `n_bands + 1`) is the decoder state (bit, pixel) before
    the first code whose run reaches pixel `k * band` or beyond, so that
    decoding from it yields exactly the events of pixels >= `k * band`.
    Checkpoints past the end of the stream hold `NO_CODES`.

    The parse can resume from a state `eer_lanes.mojo` left it in: at
    (`start_bit`, `start_pix`), after `start_events` events, with the
    checkpoints before `start_k` recorded.

    The hot loop decodes `per_load` codes from each load, without branching
    on the kind of code; any code whose run reaches the next band boundary
    or the end of the frame leaves it for the exact one-code step below.
    """
    var s = Stream(data, frames, j, p)
    var n_pixels = Int(p.n_pixels)
    var band = Int(p.band)
    var n_bands = Int(p.n_bands)
    var cp = checkpoints.unsafe_offset(j * (n_bands + 1) * 2)
    cp[unsafe_offset=0] = 0
    cp[unsafe_offset=1] = 0
    var k = start_k
    var next_boundary = k * band
    var limit = min(next_boundary, n_pixels)
    var bit = start_bit
    var pix = start_pix
    var events = start_events
    var result: Int64 = 0
    var m64 = UInt64(s.mask)
    while True:
        # fast path: no code here reaches `limit`, none starts past `srcbits`
        var hit = False
        while bit <= s.fast_end:
            var w = _peek(s, bit)
            var i = 0
            while i < s.per_load:
                var skip = Int(w & m64)
                var t = pix + skip
                if t >= limit:
                    hit = True
                    break
                var ev = Int(skip != s.mask)
                var length = s.sb + ev * s.sub
                w >>= UInt64(length)
                bit += length
                pix = t + ev
                events += ev
                i += 1
            if hit:
                break
        # one code, exactly: a band boundary, the end of the frame, or the tail
        if bit > s.srcbits:
            break
        var skip = Int(_peek(s, bit) & m64)
        var t = pix + skip
        while t >= next_boundary and k <= n_bands:
            cp[unsafe_offset=2 * k] = UInt32(bit)
            cp[unsafe_offset=2 * k + 1] = UInt32(pix)
            k += 1
            next_boundary += band
        limit = min(next_boundary, n_pixels)
        if t >= n_pixels:
            if t > n_pixels:
                result = ERR_OVERRUN
            break
        if skip == s.mask:
            pix = t
            bit += s.sb
        else:
            events += 1
            pix = t + 1
            bit += s.nb
    while k <= n_bands:
        cp[unsafe_offset=2 * k] = NO_CODES
        cp[unsafe_offset=2 * k + 1] = UInt32(n_pixels)
        k += 1
    status[unsafe_offset=j] = result if result < 0 else Int64(events)


@always_inline
def _add[
    dtype: DType, atomic: Bool
](dst: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]], i: Int, ev: Int):
    """`dst[i] += ev` (0 or 1): plainly, or atomically (skipping a 0)."""
    comptime if atomic:
        if ev != 0:
            _ = Atomic.fetch_add[ordering=Ordering.relaxed](
                dst.unsafe_offset(i), Scalar[dtype](1)
            )
    else:
        dst[unsafe_offset=i] += Scalar[dtype](ev)


@always_inline
def decode_band[
    superres: Bool, dtype: DType, atomic: Bool = False
](
    data: BytePtr,
    frames: I64Ptr,
    j: Int,
    k: Int,
    p: EerParams,
    checkpoints: U32Ptr,
    dst: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
):
    """Add the events of band `k` of frame `j` into `dst` (one group's plane).
    """
    var n_bands = Int(p.n_bands)
    var cp = checkpoints.unsafe_offset((j * (n_bands + 1) + k) * 2)
    var start = cp[unsafe_offset=0]
    if start == NO_CODES:
        return
    decode_codes[superres, dtype, atomic](
        Stream(data, frames, j, p),
        Int(start),
        Int(cp[unsafe_offset=1]),
        min((k + 1) * Int(p.band), Int(p.n_pixels)),
        SubpixelMap(p),
        dst,
    )


@always_inline
def decode_codes[
    superres: Bool, dtype: DType, atomic: Bool = False
](
    s: Stream,
    start_bit: Int,
    start_pix: Int,
    stop: Int,
    m: SubpixelMap,
    dst: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
):
    """Add the events from (`start_bit`, `start_pix`) to pixel `stop` into `dst`.

    Branch-free on the kind of code: a continuation code adds 0 to the pixel
    it reaches (which lies inside the band), an event code adds 1.
    """
    var bit = start_bit
    var pix = start_pix
    var m64 = UInt64(s.mask)

    comptime if not superres:
        while True:
            var hit = False
            while bit <= s.fast_end:
                var w = _peek(s, bit)
                var i = 0
                while i < s.per_load:
                    var skip = Int(w & m64)
                    var t = pix + skip
                    if t >= stop:
                        hit = True
                        break
                    var ev = Int(skip != s.mask)
                    _add[dtype, atomic](dst, t, ev)
                    var length = s.sb + ev * s.sub
                    w >>= UInt64(length)
                    bit += length
                    pix = t + ev
                    i += 1
                if hit:
                    break
            if hit or bit > s.srcbits:
                return
            # the stream's last codes, one at a time
            var skip = Int(_peek(s, bit) & m64)
            var t = pix + skip
            if t >= stop:
                return
            var ev = Int(skip != s.mask)
            _add[dtype, atomic](dst, t, ev)
            bit += s.sb + ev * s.sub
            pix = t + ev
    else:
        while True:
            var hit = False
            var tail = bit > s.fast_end
            var n = 1 if tail else s.per_load
            if tail and bit > s.srcbits:
                return
            var w = _peek(s, bit)
            var i = 0
            while i < n:
                var skip = Int(w & m64)
                var t = pix + skip
                if t >= stop:
                    hit = True
                    break
                var ev = Int(skip != s.mask)
                _add[dtype, atomic](dst, m.index(t, w), ev)
                var length = s.sb + ev * s.sub
                w >>= UInt64(length)
                bit += length
                pix = t + ev
                i += 1
            if hit:
                return
