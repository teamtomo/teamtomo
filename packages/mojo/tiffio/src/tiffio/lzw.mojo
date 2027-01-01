"""LZW, as TIFF files use it (compression 5).

The data is a sequence of codes of 9 to 12 bits, the first bit of each byte being
its highest. Codes below 256 are bytes; 256 empties the table, and 257 ends the
data. Every other code stands for a string that was written before: that of the
code before the one which added it, and one byte more.
"""

from std.bit import byte_swap

from .strings import WIDE, BytePtr, Packer, repeat

comptime I64Ptr = Pointer[Int64, UntrackedOrigin[mut=True]]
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


def unpack_lzw(
    source: BytePtr, size: Int, into: BytePtr, limit: Int, mut table: LZWTable
) -> Int:
    """Unpack `size` bytes, that are readable 8 bytes further, until `into` has
    `limit`. Returns how many it has, or -1 if the data is damaged."""
    var places = table.places()
    var lengths = table.lengths()
    var start = Int(into)
    var bit = 0
    var end = size * 8
    var width = 9
    var next = END + 1  # the code to add
    var at = 0
    var before = Int64(0)  # where the last string is, and its length
    var before_length = Int64(0)
    while bit + width <= end and at < limit:
        var word = byte_swap(
            source.unsafe_offset(bit >> 3)
            .unsafe_bitcast[UInt64]()
            .unsafe_load[width=1, alignment=1]()
        )
        var code = Int((word << UInt64(bit & 7)) >> UInt64(64 - width))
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
            if next >= 511:  # codes get wider one before they have to
                width = 10 if next < 1023 else (11 if next < 2047 else 12)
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
