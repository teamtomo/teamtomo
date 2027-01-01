"""Packing with deflate in a zlib wrapper, in one fast pass.

Bytes that were there before, within 32 KiB, are replaced by a reference to where,
if that is likely to take fewer bits than the bytes themselves: in an image of few
distinct values these take one or two bits each, and only long repeats are worth it.
What results is written in blocks, each with Huffman codes of its own.
"""

from std.bit import count_trailing_zeros, log2_floor
from std.math import log2

from .deflate import (
    DISTANCES,
    END_OF_BLOCK,
    LENGTH_BITS,
    LENGTHS,
    ORDER,
    adler32,
)
from .strings import BytePtr, Packer

comptime HASH_BITS = 14
comptime FARTHEST = 32768
comptime LONGEST_MATCH = 258
comptime TOKENS = 32768  # literals and matches in a block
comptime MATCH = UInt32(1) << 31
comptime REFERENCE_BITS = 20.0  # that a match takes, about


struct _Code(Movable):
    """A Huffman code: how often each symbol is there, and its bits."""

    var counts: List[UInt32]
    var bits: List[UInt32]  # the first of them lowest, as they are written
    var lengths: List[UInt8]
    var longest: Int  # bits that a code may have

    def __init__(out self, n: Int, longest: Int):
        self.counts = List[UInt32](length=n, fill=0)
        self.bits = List[UInt32](length=n, fill=0)
        self.lengths = List[UInt8](length=n, fill=0)
        self.longest = longest

    def reset(mut self):
        for i in range(len(self.counts)):
            self.counts[i] = 0

    def build(mut self):
        """Make the code that is shortest for the counts."""
        var n = len(self.counts)
        var weights = List[UInt64](capacity=n)
        var n_used = 0
        for i in range(n):
            weights.append(UInt64(self.counts[i]))
            n_used += Int(self.counts[i] > 0)
            self.lengths[i] = 0
        # readers want at least two codes
        for i in range(n):
            if n_used >= 2:
                break
            if weights[i] == 0:
                weights[i] = 1
                n_used += 1
        while not self._set_lengths(weights):
            # more alike weights have codes of more alike lengths
            for i in range(n):
                if weights[i] > 0:
                    weights[i] = (weights[i] + 1) >> 1
        var per_length = List[Int](length=17, fill=0)
        for i in range(n):
            per_length[Int(self.lengths[i])] += 1
        per_length[0] = 0
        var next = List[UInt32](length=17, fill=0)
        for length in range(1, 16):
            next[length + 1] = (next[length] + UInt32(per_length[length])) << 1
        for i in range(n):
            var length = Int(self.lengths[i])
            if length == 0:
                continue
            var code = next[length]
            next[length] += 1
            var reversed = UInt32(0)
            for _ in range(length):
                reversed = reversed << 1 | (code & 1)
                code >>= 1
            self.bits[i] = reversed

    def _set_lengths(mut self, weights: List[UInt64]) -> Bool:
        """Huffman's algorithm; False if a code is too long."""
        # symbols by weight: keys of both, so that sorting is simple
        var leaves = List[UInt64]()
        for i in range(len(weights)):
            if weights[i] > 0:
                leaves.append(weights[i] << 16 | UInt64(i))
        sort(leaves)
        var n = len(leaves)
        # nodes: the leaves, then those that join two, which come by weight too
        var joined = List[UInt64](capacity=n)
        var parents = List[Int](length=2 * n, fill=0)
        var leaf = 0
        var node = 0
        for k in range(n - 1):
            var sum = UInt64(0)
            for _ in range(2):
                if node >= len(joined) or (
                    leaf < n and leaves[leaf] >> 16 <= joined[node]
                ):
                    sum += leaves[leaf] >> 16
                    parents[leaf] = n + k
                    leaf += 1
                else:
                    sum += joined[node]
                    parents[n + node] = n + k
                    node += 1
            joined.append(sum)
        var depths = List[Int](length=2 * n, fill=0)
        for i in reversed(range(2 * n - 2)):
            depths[i] = depths[parents[i]] + 1
            if i < n:
                if depths[i] > self.longest:
                    return False
                self.lengths[Int(leaves[i] & 0xFFFF)] = UInt8(depths[i])
        return True


struct _Writer(Movable):
    """Writes numbers of some bits, the lowest bit first."""

    var into: BytePtr
    var at: Int
    var held: UInt64
    var n_held: Int

    def __init__(out self, into: BytePtr, at: Int):
        self.into = into
        self.at = at
        self.held = 0
        self.n_held = 0

    @always_inline
    def add(mut self, value: UInt32, n: Int):
        """Hold `n` more bits: `flush` before there are more than 64."""
        self.held |= UInt64(value) << UInt64(self.n_held)
        self.n_held += n

    @always_inline
    def flush(mut self):
        """Write the whole bytes: fewer than 8 bits stay."""
        self.into.unsafe_offset(self.at).unsafe_bitcast[UInt64]().unsafe_store[
            alignment=1
        ](self.held)
        var n = self.n_held >> 3
        self.at += n
        self.held >>= UInt64(8 * n) if n < 8 else 0
        if n == 8:
            self.held = 0
        self.n_held &= 7


struct Deflater(Movable, Packer):
    """Memory for `pack`, to use again for the next strip."""

    var heads: List[Int32]  # the last place of each hash of 4 bytes
    var tokens: List[UInt32]  # a byte, or MATCH | length << 16 | distance - 1
    var literals: _Code
    var distances: _Code
    var length_codes: _Code
    var length_symbols: List[UInt8]  # by the length of a match
    var length_values: List[Int]
    var length_bits: List[Int]
    var distance_values: List[Int]
    var order: List[Int]

    def __init__(out self):
        self.heads = List[Int32](length=1 << HASH_BITS, fill=-1)
        self.tokens = List[UInt32](length=TOKENS, fill=0)
        self.literals = _Code(286, 15)
        self.distances = _Code(30, 15)
        self.length_codes = _Code(19, 7)
        self.length_values = materialize[LENGTHS]()
        self.length_bits = materialize[LENGTH_BITS]()
        self.distance_values = materialize[DISTANCES]()
        self.order = materialize[ORDER]()
        self.length_symbols = List[UInt8](length=LONGEST_MATCH + 1, fill=0)
        for symbol in range(29):
            for length in range(self.length_values[symbol], LONGEST_MATCH + 1):
                self.length_symbols[length] = UInt8(symbol)

    def pack(mut self, source: BytePtr, size: Int, into: BytePtr) -> Int:
        """Pack `size` bytes, at least 1, into at most `most_packed(size)`.

        Returns how many there are.
        """
        into[unsafe_offset=0] = 0x78  # deflate, looking 32 KiB back
        into[unsafe_offset=1] = 0x01
        var writer = _Writer(into, 2)
        for i in range(1 << HASH_BITS):
            self.heads[i] = -1
        var shortest = _shortest_match(source, size)
        var at = 0
        while at < size:
            self.literals.reset()
            self.distances.reset()
            var n = 0
            at = self._find(source, at, size, shortest, n)
            self._write_block(writer, n, at == size)
        # up to a whole byte, and then the checksum, highest byte first
        writer.add(0, (8 - writer.n_held) & 7)
        writer.flush()
        var sum = adler32(source, size)
        for i in range(4):
            into[unsafe_offset=writer.at + i] = UInt8(
                (sum >> UInt32(24 - 8 * i)) & 255
            )
        return writer.at + 4

    def _find(
        mut self,
        source: BytePtr,
        start: Int,
        size: Int,
        shortest: Int,
        mut n: Int,
    ) -> Int:
        """Turn bytes from `start` on into the `n` tokens of a block, and count
        their symbols. Returns where the next block starts."""
        var at = start
        var tokens = self.tokens.unsafe_ptr()
        var heads = self.heads.unsafe_ptr()
        var counts = self.literals.counts.unsafe_ptr()
        while n < TOKENS and at < size:
            if at + 8 <= size:
                var here = _load4(source, at)
                var slot = Int((here * 0x9E3779B1) >> (32 - HASH_BITS))
                var before = Int(heads[unsafe_offset=slot])
                heads[unsafe_offset=slot] = Int32(at)
                if (
                    before >= 0
                    and at - before <= FARTHEST
                    and _load4(source, before) == here
                ):
                    var length = _match(source, before, at, size)
                    if length >= shortest:
                        var distance = at - before
                        tokens[unsafe_offset=n] = (
                            MATCH | UInt32(length) << 16 | UInt32(distance - 1)
                        )
                        n += 1
                        counts[
                            unsafe_offset=257 + Int(self.length_symbols[length])
                        ] += 1
                        self.distances.counts[_distance_symbol(distance)] += 1
                        at += length
                        continue
            var byte = source[unsafe_offset=at]
            tokens[unsafe_offset=n] = UInt32(byte)
            counts[unsafe_offset=Int(byte)] += 1
            n += 1
            at += 1
        return at

    def _write_block(mut self, mut writer: _Writer, n: Int, is_last: Bool):
        self.literals.counts[END_OF_BLOCK] = 1
        self.literals.build()
        self.distances.build()
        writer.add(UInt32(is_last) | 2 << 1, 3)
        self._write_codes(writer)
        var bits = self.literals.bits.unsafe_ptr()
        var lengths = self.literals.lengths.unsafe_ptr()
        for i in range(n):
            var token = self.tokens.unsafe_ptr()[unsafe_offset=i]
            if token & MATCH == 0:
                var byte = Int(token)
                writer.add(
                    bits[unsafe_offset=byte], Int(lengths[unsafe_offset=byte])
                )
                writer.flush()
                continue
            var length = Int(token >> 16) & 0x7FFF
            var distance = Int(token & 0xFFFF) + 1
            var symbol = Int(self.length_symbols[length])
            writer.add(
                bits[unsafe_offset=257 + symbol],
                Int(lengths[unsafe_offset=257 + symbol]),
            )
            writer.add(
                UInt32(length - self.length_values[symbol]),
                self.length_bits[symbol],
            )
            symbol = _distance_symbol(distance)
            writer.add(
                self.distances.bits[symbol],
                Int(self.distances.lengths[symbol]),
            )
            writer.add(
                UInt32(distance - self.distance_values[symbol]),
                max(0, (symbol >> 1) - 1),
            )
            writer.flush()
        writer.add(
            self.literals.bits[END_OF_BLOCK],
            Int(self.literals.lengths[END_OF_BLOCK]),
        )
        writer.flush()

    def _write_codes(mut self, mut writer: _Writer):
        """Write the lengths of both codes, which readers make the codes from.
        """
        var lengths = List[UInt8](capacity=316)
        for length in self.literals.lengths:
            lengths.append(length)
        for length in self.distances.lengths:
            lengths.append(length)
        # pairs of a symbol and what follows it: runs have symbols of their own
        var symbols = List[Int]()
        var extras = List[Int]()
        var i = 0
        while i < len(lengths):
            var value = Int(lengths[i])
            var run = 1
            while i + run < len(lengths) and Int(lengths[i + run]) == value:
                run += 1
            i += run
            if value != 0:
                symbols.append(value)
                extras.append(0)
                run -= 1
            while run >= 3:
                var most = 6 if value != 0 else 138
                var n = min(run, most)
                if value != 0:
                    symbols.append(16)
                    extras.append(n - 3)
                elif n <= 10:
                    symbols.append(17)
                    extras.append(n - 3)
                else:
                    symbols.append(18)
                    extras.append(n - 11)
                run -= n
            for _ in range(run):
                symbols.append(value)
                extras.append(0)
        self.length_codes.reset()
        for symbol in symbols:
            self.length_codes.counts[symbol] += 1
        self.length_codes.build()
        writer.add(286 - 257, 5)
        writer.add(30 - 1, 5)
        writer.add(19 - 4, 4)
        writer.flush()
        for symbol in self.order:
            writer.add(UInt32(self.length_codes.lengths[symbol]), 3)
            writer.flush()
        for j in range(len(symbols)):
            var symbol = symbols[j]
            writer.add(
                self.length_codes.bits[symbol],
                Int(self.length_codes.lengths[symbol]),
            )
            if symbol >= 16:
                var n = 2 if symbol == 16 else (3 if symbol == 17 else 7)
                writer.add(UInt32(extras[j]), n)
            writer.flush()


@always_inline
def _load4(source: BytePtr, at: Int) -> UInt32:
    return (
        source.unsafe_offset(at)
        .unsafe_bitcast[UInt32]()
        .unsafe_load[width=1, alignment=1]()
    )


@always_inline
def _load8(source: BytePtr, at: Int) -> UInt64:
    return (
        source.unsafe_offset(at)
        .unsafe_bitcast[UInt64]()
        .unsafe_load[width=1, alignment=1]()
    )


@always_inline
def _match(source: BytePtr, before: Int, at: Int, size: Int) -> Int:
    """How many bytes are the same from two places on."""
    var most = min(LONGEST_MATCH, size - at)
    var n = 0
    while n + 8 <= most:
        var difference = _load8(source, before + n) ^ _load8(source, at + n)
        if difference != 0:
            return n + (Int(count_trailing_zeros(difference)) >> 3)
        n += 8
    while (
        n < most
        and source[unsafe_offset=before + n] == source[unsafe_offset=at + n]
    ):
        n += 1
    return n


@always_inline
def _distance_symbol(distance: Int) -> Int:
    """Two symbols for each power of two."""
    if distance <= 2:
        return distance - 1
    var d = distance - 1
    var power = log2_floor(d)
    return 2 * power + ((d >> (power - 1)) & 1)


def _shortest_match(source: BytePtr, size: Int) -> Int:
    """The length from which a match takes fewer bits than its bytes do."""
    var counts = List[Int](length=256, fill=0)
    var n = 0
    for i in range(0, size, max(1, size // 8192)):
        counts[Int(source[unsafe_offset=i])] += 1
        n += 1
    var bits = Float64(0)  # of a byte, on average
    for count in counts:
        if count > 0:
            var share = Float64(count) / Float64(n)
            bits -= share * log2(share)
    return max(4, min(32, Int(REFERENCE_BITS / max(bits, 0.5))))
