"""LZW, as TIFF files use it (compression 5).

The data is a sequence of codes of 9 to 12 bits, the first bit of each byte being
its highest. Codes below 256 are bytes; 256 empties the table, and 257 ends the
data. Every other code stands for a string that was written before: that of the
code before the one which added it, and one byte more.
"""

from std.bit import byte_swap

from .strings import WIDE, BytePtr, Packer, repeat

comptime I64Ptr = Pointer[Int64, UntrackedOrigin[mut=True]]
comptime U16Ptr = Pointer[UInt16, UntrackedOrigin[mut=True]]
comptime CODES = 4096
comptime CLEAR = 256
comptime END = 257


struct LZWTable(Movable):
    """Where the string of each code is, and its length: memory for `unpack_lzw`.

    Those of single bytes are in a list of all bytes, so that they are strings like
    the others: in noisy data, which of both comes next can't be foreseen.
    """

    var _bytes: List[UInt8]
    var _values: List[Int64]

    def __init__(out self):
        self._bytes = List[UInt8](length=256 + WIDE, fill=0)
        self._values = List[Int64](length=2 * CODES, fill=0)
        var first = Int64(Int(self._bytes.unsafe_ptr()))
        for i in range(256):
            self._bytes[i] = UInt8(i)
            self._values[i] = first + Int64(i)
            self._values[CODES + i] = 1

    def places(mut self) -> I64Ptr:
        """The address of the string of each code."""
        return I64Ptr(unsafe_from_address=Int(self._values.unsafe_ptr()))

    def lengths(mut self) -> I64Ptr:
        return self.places().unsafe_offset(CODES)


@always_inline
def _code(source: BytePtr, bit: Int, width: Int) -> Int:
    """The code of `width` bits that starts at a bit."""
    var word = byte_swap(
        source.unsafe_offset(bit >> 3)
        .unsafe_bitcast[UInt64]()
        .unsafe_load[width=1, alignment=1]()
    )
    return Int((word << UInt64(bit & 7)) >> UInt64(64 - width))


@always_inline
def _width(next: Int) -> Int:
    """The bits of a code, when `next` is to be added. Codes get wider one before
    they have to."""
    return 9 if next < 511 else (
        10 if next < 1023 else (11 if next < 2047 else 12)
    )


def unpack_lzw(
    source: BytePtr,
    size: Int,
    into: BytePtr,
    limit: Int,
    mut table: LZWTable,
    first_bit: Int = 0,
) -> Int:
    """Unpack `size` bytes, that are readable 8 bytes further, until `into` has
    `limit`. Returns how many it has, or -1 if the data is damaged.

    `first_bit` is where to start: at 0, or after a code that empties the table.
    """
    var places = table.places()
    var lengths = table.lengths()
    var start = Int(into)
    var bit = first_bit
    var end = size * 8
    var width = 9
    var next = END + 1  # the code to add
    var at = 0
    var before = Int64(0)  # where the last string is, and its length
    var before_length = Int64(0)
    while bit + width <= end and at < limit:
        var code = _code(source, bit, width)
        bit += width
        if code == CLEAR:
            width = 9
            next = END + 1
            before_length = 0
            continue
        if code == END:
            break
        # the byte more is the first of this string, which is written next
        var is_new = False
        if before_length > 0 and next < CODES:
            places[unsafe_offset=next] = before
            lengths[unsafe_offset=next] = before_length + 1
            is_new = code == next
            next += 1
            if next >= 511:
                width = _width(next)
        if code >= next:
            return -1
        var place = Int(places[unsafe_offset=code])
        before = Int64(start + at)
        before_length = lengths[unsafe_offset=code]
        var length = Int(before_length)
        if length <= WIDE and not is_new and at + WIDE <= limit:
            into.unsafe_offset(at).unsafe_store(
                BytePtr(unsafe_from_address=place).unsafe_load[width=WIDE]()
            )
            at += length
        elif code < CLEAR:
            into[unsafe_offset=at] = UInt8(code)
            at += 1
        else:
            length = min(length, limit - at)
            repeat(into, at, place - start, length, limit)
            at += length
    return at


# Every code that empties the table starts a piece of the data that can be unpacked
# without what is before it. Programs empty the table when it is full, so that all
# pieces have as many codes, and thus bits: where they start is known from the
# length of the first. What they unpack to is not, and has to be measured. If each
# piece ends right where the next is thought to start, all of them do start there.

comptime FIRST_PIECE = 9  # the bit after the code that the data starts with


def _measure(
    source: BytePtr, size: Int, first_bit: Int, lengths: U16Ptr
) -> Tuple[Int, Int, Int]:
    """The bytes that the codes from a bit stand for, until the table is emptied or
    the data ends; the bit after them, and the last code: -1 if it is damaged."""
    var bit = first_bit
    var end = size * 8
    var width = 9
    var next = END + 1
    var total = 0
    var before = 0
    while bit + width <= end:
        var code = _code(source, bit, width)
        bit += width
        if code == CLEAR or code == END:
            return total, bit, code
        if before > 0 and next < CODES:
            lengths[unsafe_offset=next] = UInt16(before + 1)
            next += 1
            if next >= 511:
                width = _width(next)
        if code >= next:
            return total, bit, -1
        before = Int(lengths[unsafe_offset=code])
        total += before
    return total, bit, END


def piece_bits(source: BytePtr, size: Int) -> Int:
    """The bits of each piece, or 0 if the data doesn't seem to have equal ones.

    There are `ceildiv(size * 8 - FIRST_PIECE, bits)` of them.
    """
    if size < 8 or _code(source, 0, 9) != CLEAR:
        return 0
    var memory = _single_bytes()
    var lengths = U16Ptr(unsafe_from_address=Int(memory.unsafe_ptr()))
    var first = _measure(source, size, FIRST_PIECE, lengths)
    var second = _measure(source, size, first[1], lengths)
    _ = memory^  # used by address only: keep it alive until here
    var bits = first[1] - FIRST_PIECE
    if first[2] != CLEAR or second[2] != CLEAR or second[1] - first[1] != bits:
        return 0
    return bits


def measure_pieces(
    source: BytePtr, size: Int, bits: Int, first: Int, stop: Int, sizes: I64Ptr
) -> Bool:
    """Set the bytes that pieces `first` to `stop` unpack to.

    False if one of them doesn't end where the next should start.
    """
    var memory = _single_bytes()
    var lengths = U16Ptr(unsafe_from_address=Int(memory.unsafe_ptr()))
    var is_good = True
    for piece in range(first, stop):
        var start = FIRST_PIECE + piece * bits
        var found = _measure(source, size, start, lengths)
        sizes[unsafe_offset=piece] = Int64(found[0])
        var is_last = start + bits >= size * 8
        if found[2] < 0 or (
            not is_last and (found[2] != CLEAR or found[1] != start + bits)
        ):
            is_good = False
            break
    _ = memory^
    return is_good


def unpack_pieces(
    source: BytePtr,
    size: Int,
    bits: Int,
    first: Int,
    stop: Int,
    places: I64Ptr,
    into: BytePtr,
) -> Bool:
    """Unpack pieces `first` to `stop`, each to its place, which ends at that of the
    next. False if one is damaged."""
    var table = LZWTable()
    for piece in range(first, stop):
        var place = Int(places[unsafe_offset=piece])
        var length = Int(places[unsafe_offset=piece + 1]) - place
        var n = unpack_lzw(
            source,
            size,
            into.unsafe_offset(place),
            length,
            table,
            FIRST_PIECE + piece * bits,
        )
        if n != length:
            return False
    return True


def _single_bytes() -> List[UInt16]:
    """The lengths of the strings of all codes, before any is added."""
    return List[UInt16](length=CODES, fill=1)


comptime U32Ptr = Pointer[UInt32, UntrackedOrigin[mut=True]]
comptime SLOT_BITS = 13
comptime SLOTS = 1 << SLOT_BITS  # at most half of them are used
comptime EMPTY = UInt32(0xFFFFFFFF)
comptime LAST = 4094  # the last code that is added before the table is emptied


struct LZWPacker(Movable, Packer):
    """The codes by their strings: memory for `pack`, to use for every strip.

    A string is the code of all but its last byte, and that byte. Each slot holds
    these 20 bits and the 12 of the string's own code. It is the first free one
    from where the string's hash points to.
    """

    var _slots: List[UInt32]

    def __init__(out self):
        self._slots = List[UInt32](length=SLOTS, fill=EMPTY)

    def pack(mut self, source: BytePtr, size: Int, into: BytePtr) -> Int:
        """Pack `size` bytes, at least 1, into at most `most_packed(size)`.

        Returns how many there are.
        """
        var slots = U32Ptr(unsafe_from_address=Int(self._slots.unsafe_ptr()))
        var bits = _BitWriter(into)
        bits.write(CLEAR, 9)
        self._empty(slots)
        var width = 9
        var next = END + 1  # the code to add
        var code = UInt32(source[unsafe_offset=0])  # of the string so far
        for i in range(1, size):
            var string = code << 8 | UInt32(source[unsafe_offset=i])
            var slot = Int((string * 0x9E3779B1) >> (32 - SLOT_BITS))
            var held = slots[unsafe_offset=slot]
            while held >> 12 != string and held != EMPTY:
                slot = (slot + 1) & (SLOTS - 1)
                held = slots[unsafe_offset=slot]
            if held != EMPTY:
                code = held & 4095
                continue
            bits.write(Int(code), width)
            code = string & 255
            slots[unsafe_offset=slot] = string << 12 | UInt32(next)
            next += 1
            # codes get wider one before they have to, as TIFF has it
            if next >> width != 0:
                width += 1
            if next > LAST:
                bits.write(CLEAR, width)
                self._empty(slots)
                width = 9
                next = END + 1
        bits.write(Int(code), width)
        # readers add a code here too
        if (next + 1) >> width != 0 and width < 12:
            width += 1
        bits.write(END, width)
        return bits.finish()

    @staticmethod
    def _empty(slots: U32Ptr):
        for i in range(0, SLOTS, 16):
            slots.unsafe_offset(i).unsafe_store(SIMD[DType.uint32, 16](EMPTY))


struct _BitWriter(Movable):
    """Writes numbers of some bits, the highest bit first."""

    var into: BytePtr
    var at: Int
    var held: UInt64  # the last `n_held` bits are yet to be written
    var n_held: Int

    def __init__(out self, into: BytePtr):
        self.into = into
        self.at = 0
        self.held = 0
        self.n_held = 0

    @always_inline
    def write(mut self, value: Int, n: Int):
        self.held = self.held << UInt64(n) | UInt64(value)
        self.n_held += n
        if self.n_held >= 32:
            self.n_held -= 32
            var word = UInt32((self.held >> UInt64(self.n_held)) & 0xFFFFFFFF)
            self.into.unsafe_offset(self.at).unsafe_bitcast[
                UInt32
            ]().unsafe_store[alignment=1](byte_swap(word))
            self.at += 4

    def finish(mut self) -> Int:
        """Write the bits that are left; how many bytes there are in all."""
        while self.n_held > 0:
            var shift = self.n_held - 8
            var byte = self.held >> UInt64(
                shift
            ) if shift >= 0 else self.held << UInt64(-shift)
            self.into[unsafe_offset=self.at] = UInt8(byte & 255)
            self.at += 1
            self.n_held -= 8
        return self.at
