"""LZW, as TIFF files use it (compression 5).

The data is a sequence of codes of 9 to 12 bits, the first bit of each byte being
its highest. Codes below 256 are bytes; 256 empties the table, and 257 ends the
data. Every other code stands for a string that was written before: that of the
code before the one which added it, and one byte more.
"""

from std.bit import byte_swap

from .strings import WIDE, BytePtr, repeat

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
