"""Deflate in a zlib wrapper, as TIFF files use it (compressions 8 and 32946).

The formats are those of RFC 1950 (the wrapper) and RFC 1951 (deflate): blocks of
Huffman codes, for bytes and for repeats of what was written before.
"""

from std.memory import unsafe_memcpy

from .strings import BytePtr, repeat

comptime LONGEST = 15  # bits of a code
comptime FAST = 10  # bits of the codes that one look at a table finds
comptime END_OF_BLOCK = 256
comptime MOST_MORE = 64 * 1024 * 1024  # bytes to unpack only for the checksum

comptime LENGTHS: List[Int] = [
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    15,
    17,
    19,
    23,
    27,
    31,
    35,
    43,
    51,
    59,
    67,
    83,
    99,
    115,
    131,
    163,
    195,
    227,
    258,
]
comptime LENGTH_BITS: List[Int] = [
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    2,
    2,
    2,
    2,
    3,
    3,
    3,
    3,
    4,
    4,
    4,
    4,
    5,
    5,
    5,
    5,
    0,
]
comptime DISTANCES: List[Int] = [
    1,
    2,
    3,
    4,
    5,
    7,
    9,
    13,
    17,
    25,
    33,
    49,
    65,
    97,
    129,
    193,
    257,
    385,
    513,
    769,
    1025,
    1537,
    2049,
    3073,
    4097,
    6145,
    8193,
    12289,
    16385,
    24577,
]
comptime ORDER: List[Int] = [
    16,
    17,
    18,
    0,
    8,
    7,
    9,
    6,
    10,
    5,
    11,
    4,
    12,
    3,
    13,
    2,
    14,
    1,
    15,
]


struct _Bits(Movable):
    """The bits of some bytes, the lowest of each first."""

    var source: BytePtr
    var size: Int
    var at: Int  # the byte to take next
    var held: UInt64
    var n_held: Int

    def __init__(out self, source: BytePtr, size: Int):
        self.source = source
        self.size = size
        self.at = 0
        self.held = 0
        self.n_held = 0

    @always_inline
    def fill(mut self):
        """Hold at least 56 bits: zeros, after the last byte."""
        if self.at < self.size:
            var word = (
                self.source.unsafe_offset(self.at)
                .unsafe_bitcast[UInt64]()
                .unsafe_load[width=1, alignment=1]()
            )
            self.held |= word << UInt64(self.n_held)
        self.at += (63 - self.n_held) >> 3
        self.n_held |= 56

    @always_inline
    def drop(mut self, n: Int):
        self.held >>= UInt64(n)
        self.n_held -= n

    @always_inline
    def take(mut self, n: Int) -> Int:
        """The next `n` bits, of those held, as a number."""
        var value = Int(self.held & ((UInt64(1) << UInt64(n)) - 1))
        self.drop(n)
        return value

    def position(self) -> Int:
        """The byte that the next bit is in."""
        return self.at - (self.n_held >> 3)

    def is_past_end(self) -> Bool:
        return self.at * 8 - self.n_held > self.size * 8

    def move_to(mut self, at: Int):
        """Go on from the start of byte `at`."""
        self.at = at
        self.held = 0
        self.n_held = 0


struct _Codes(Movable):
    """A Huffman code: which symbol each sequence of bits stands for."""

    var fast: List[UInt16]  # by the next bits: symbol * 16 + length, or 0
    var counts: List[Int]  # codes of each length
    var symbols: List[UInt16]  # in the order of their codes

    def __init__(out self):
        self.fast = List[UInt16](length=1 << FAST, fill=0)
        self.counts = List[Int](length=LONGEST + 1, fill=0)
        self.symbols = List[UInt16](length=320, fill=0)

    def set(mut self, lengths: List[UInt8], start: Int, n: Int) -> Bool:
        """Set the code from the length of each symbol's; False if there is none.
        """
        for i in range(LONGEST + 1):
            self.counts[i] = 0
        for i in range(n):
            self.counts[Int(lengths[start + i])] += 1
        self.counts[0] = 0
        var left = 1
        var next = List[Int](length=LONGEST + 2, fill=0)  # code of each length
        var place = List[Int](length=LONGEST + 2, fill=0)  # in `symbols`
        for length in range(1, LONGEST + 1):
            left = left * 2 - self.counts[length]
            if left < 0:
                return False
            next[length + 1] = (next[length] + self.counts[length]) << 1
            place[length + 1] = place[length] + self.counts[length]
        for i in range(1 << FAST):
            self.fast[i] = 0
        for symbol in range(n):
            var length = Int(lengths[start + symbol])
            if length == 0:
                continue
            self.symbols[place[length]] = UInt16(symbol)
            place[length] += 1
            var code = next[length]
            next[length] += 1
            if length <= FAST:
                # codes come highest bit first, other than all else
                var reversed = 0
                for _ in range(length):
                    reversed = reversed << 1 | (code & 1)
                    code >>= 1
                while reversed < 1 << FAST:
                    self.fast[reversed] = UInt16(symbol << 4 | length)
                    reversed += 1 << length
        return True

    @always_inline
    def read(self, mut bits: _Bits) -> Int:
        """The symbol of the next code, of the bits held, or -1."""
        var entry = Int(
            self.fast.unsafe_ptr()[
                unsafe_offset=Int(bits.held & ((1 << FAST) - 1))
            ]
        )
        if entry != 0:
            bits.drop(entry & 15)
            return entry >> 4
        return self._read_long(bits)

    def _read_long(self, mut bits: _Bits) -> Int:
        var code = 0
        var first = 0  # code of the length, and its place in `symbols`
        var place = 0
        for length in range(1, LONGEST + 1):
            code |= Int((bits.held >> UInt64(length - 1)) & 1)
            var count = self.counts[length]
            if code - first < count:
                bits.drop(length)
                return Int(self.symbols[place + code - first])
            place += count
            first = (first + count) << 1
            code <<= 1
        return -1


struct Inflater(Movable):
    """Memory for `unpack`, to use again for the next strip."""

    var literals: _Codes
    var distances: _Codes
    var was_cut: Bool  # whether there was more than `limit`
    var lengths: List[UInt8]
    var length_values: List[Int]
    var length_bits: List[Int]
    var distance_values: List[Int]
    var order: List[Int]

    def __init__(out self):
        self.literals = _Codes()
        self.distances = _Codes()
        self.was_cut = False
        self.lengths = List[UInt8](length=320, fill=0)
        self.length_values = materialize[LENGTHS]()
        self.length_bits = materialize[LENGTH_BITS]()
        self.distance_values = materialize[DISTANCES]()
        self.order = materialize[ORDER]()

    def unpack(
        mut self, source: BytePtr, size: Int, into: BytePtr, limit: Int
    ) -> Int:
        """Unpack `size` bytes, that are readable 8 bytes further. Returns how many
        `into` has then, of at most `limit`, or -1 if the data is damaged."""
        var n = self._unpack(source, size, into, limit)
        # the checksum is of all there is, which may be more than is asked for: a
        # last strip can have as many rows as the others
        var room = 2 * limit
        while self.was_cut:
            if room > max(2 * limit, MOST_MORE):
                return -1
            var all = List[UInt8](unsafe_uninit_length=room)
            var bytes = BytePtr(unsafe_from_address=Int(all.unsafe_ptr()))
            n = min(limit, self._unpack(source, size, bytes, room))
            _ = all^  # used by address only: keep it alive until here
            room *= 4
        return n

    def _unpack(
        mut self, source: BytePtr, size: Int, into: BytePtr, limit: Int
    ) -> Int:
        self.was_cut = False
        if size < 2:
            return -1
        var first = Int(source[unsafe_offset=0])
        var second = Int(source[unsafe_offset=1])
        # deflate, without a dictionary that had to be known before
        if first & 15 != 8 or (first << 8 | second) % 31 != 0 or second & 32:
            return -1
        var bits = _Bits(source, size)
        bits.move_to(2)
        var at = 0
        var is_last = False
        while not is_last:
            bits.fill()
            is_last = bits.take(1) == 1
            var kind = bits.take(2)
            if kind == 0:
                at = self._stored(bits, into, at, limit)
            elif kind == 1 or kind == 2:
                if not (self._fixed() if kind == 1 else self._dynamic(bits)):
                    return -1
                at = self._block(bits, into, at, limit)
            else:
                return -1
            if at < 0 or bits.is_past_end():
                return -1
            if self.was_cut:
                return at
        var end = bits.position()
        if end + 4 > size:
            return -1
        var expected = UInt32(0)
        for i in range(4):
            expected = expected << 8 | UInt32(source[unsafe_offset=end + i])
        return at if _adler32(into, at) == expected else -1

    def _stored(
        mut self, mut bits: _Bits, into: BytePtr, at: Int, limit: Int
    ) -> Int:
        """Copy a block that isn't packed; where the output ends then, or -1."""
        var start = bits.position()
        if start + 4 > bits.size:
            return -1
        bits.move_to(start)
        bits.fill()
        var size = bits.take(16)
        if size ^ bits.take(16) != 0xFFFF or start + 4 + size > bits.size:
            return -1
        var n = min(size, limit - at)
        self.was_cut = n < size
        unsafe_memcpy(
            dest=into.unsafe_offset(at),
            src=bits.source.unsafe_offset(start + 4),
            count=n,
        )
        bits.move_to(start + 4 + size)
        return at + n

    def _block(
        mut self, mut bits: _Bits, into: BytePtr, start: Int, limit: Int
    ) -> Int:
        """Unpack a block; where the output ends then, or -1."""
        var at = start
        while True:
            bits.fill()  # enough for a length and a distance
            var symbol = self.literals.read(bits)
            if symbol < END_OF_BLOCK:
                if symbol < 0 or bits.is_past_end():
                    return -1
                if at == limit:
                    self.was_cut = True
                    return at
                into[unsafe_offset=at] = UInt8(symbol)
                at += 1
                continue
            if symbol == END_OF_BLOCK:
                return at
            symbol -= END_OF_BLOCK + 1
            if symbol >= 29:
                return -1
            var length = self.length_values[symbol] + bits.take(
                self.length_bits[symbol]
            )
            symbol = self.distances.read(bits)
            if symbol < 0 or symbol >= 30 or bits.is_past_end():
                return -1
            var distance = self.distance_values[symbol] + bits.take(
                max(0, (symbol >> 1) - 1)
            )
            if distance > at:
                return -1
            if at + length > limit:
                self.was_cut = True
                length = limit - at
            repeat(into, at, at - distance, length, limit)
            at += length
            if self.was_cut:
                return at

    def _fixed(mut self) -> Bool:
        for i in range(288):
            self.lengths[i] = UInt8(
                8 if i < 144 else (9 if i < 256 else (7 if i < 280 else 8))
            )
        for i in range(288, 318):
            self.lengths[i] = 5
        return self.literals.set(self.lengths, 0, 288) and self.distances.set(
            self.lengths, 288, 30
        )

    def _dynamic(mut self, mut bits: _Bits) -> Bool:
        """Read the codes of a block."""
        var n_literals = bits.take(5) + 257
        var n_distances = bits.take(5) + 1
        var n_lengths = bits.take(4) + 4
        if n_literals > 286 or n_distances > 30:
            return False
        for i in range(19):
            self.lengths[i] = 0
        for i in range(n_lengths):
            bits.fill()
            self.lengths[self.order[i]] = UInt8(bits.take(3))
        if not self.literals.set(self.lengths, 0, 19):
            return False
        var i = 0
        while i < n_literals + n_distances:
            bits.fill()
            var symbol = self.literals.read(bits)
            if symbol < 0 or bits.is_past_end():
                return False
            if symbol < 16:
                self.lengths[i] = UInt8(symbol)
                i += 1
                continue
            var value = UInt8(0)
            var times: Int
            if symbol == 16:
                if i == 0:
                    return False
                value = self.lengths[i - 1]
                times = 3 + bits.take(2)
            elif symbol == 17:
                times = 3 + bits.take(3)
            else:
                times = 11 + bits.take(7)
            if i + times > n_literals + n_distances:
                return False
            for _ in range(times):
                self.lengths[i] = value
                i += 1
        if self.lengths[END_OF_BLOCK] == 0:
            return False
        return self.literals.set(self.lengths, 0, n_literals) and (
            self.distances.set(self.lengths, n_literals, n_distances)
        )


def _adler32(bytes: BytePtr, n: Int) -> UInt32:
    """The checksum at the end of zlib's data."""
    var a = UInt32(1)
    var b = UInt32(0)
    var i = 0
    while i < n:
        # as many as 32 bits can sum
        var stop = min(i + 5552, n)
        while i < stop:
            a += UInt32(bytes[unsafe_offset=i])
            b += a
            i += 1
        a %= 65521
        b %= 65521
    return b << 16 | a
