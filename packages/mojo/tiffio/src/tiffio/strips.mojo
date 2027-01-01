"""Reading strips, and turning them into the values of images.

An image is stored as strips of rows, each packed on its own. Every strip is read,
unpacked and converted by one thread, straight to where its values belong if they
need no conversion.
"""

from std.bit import byte_swap
from std.ffi import external_call
from std.sys import size_of

from .deflate import Inflater
from .lzw import LZWTable, unpack_lzw
from .strings import BytePtr, Packer

comptime I64Ptr = Pointer[Int64, UntrackedOrigin[mut=True]]
comptime Ptr[dtype: DType] = Pointer[Scalar[dtype], UntrackedOrigin[mut=True]]

comptime NONE = 1
comptime LZW = 5
comptime DEFLATE = 8
comptime OLD_DEFLATE = 32946
comptime PADDING = 16  # bytes that the decoders may read past a strip
comptime WIDTH = 16
#: Integers of a strip in the table: the byte it starts at, its bytes in the file,
#: the place of its first value in the output, and how many values it has.
comptime FIELDS = 4


@fieldwise_init
struct Packing(ImplicitlyCopyable, Movable):
    """How the values of a file are stored."""

    var compression: Int
    var differences: Bool  # each value but the first of a row, from the last
    var swap: Bool  # whether their bytes are in the other order than here
    var width: Int  # of a row


def read_strips[
    stored: DType, dtype: DType
](
    fd: Int,
    table: I64Ptr,
    first: Int,
    stop: Int,
    packing: Packing,
    into: Ptr[dtype],
    memory: Int = 0,
) -> Int:
    """Read strips `first` to `stop` of a table, as `dtype`.

    Returns -1, or the first strip that is damaged or cut short. If `memory` isn't 0,
    the strips are read from there, rather than from the file: the table has their
    places after that address, and `PADDING` bytes after the last can be read.
    """
    comptime size = size_of[Scalar[stored]]()
    comptime is_direct = stored == dtype
    var lzw = LZWTable()
    var inflater = Inflater()
    var packed = List[UInt8]()
    var scratch = List[Scalar[stored]]()
    var i = first
    while i < stop:
        # the strips that follow each other in the file are read at once
        var start = Int(table[unsafe_offset=FIELDS * i])
        var end = start
        var after = i
        while (
            after < stop
            and Int(table[unsafe_offset=FIELDS * after]) == end
            and (packing.compression != NONE or after == i)
        ):
            end += Int(table[unsafe_offset=FIELDS * after + 1])
            after += 1
        if packing.compression != NONE and memory == 0:
            if len(packed) < end - start + PADDING:
                packed = List[UInt8](unsafe_uninit_length=end - start + PADDING)
            if not read_bytes(fd, start, end - start, _bytes(packed)):
                return i
        for strip in range(i, after):
            var entry = table.unsafe_offset(FIELDS * strip)
            var count = Int(entry[unsafe_offset=3])
            var target = into.unsafe_offset(Int(entry[unsafe_offset=2]))
            var values: Ptr[stored]
            comptime if is_direct:
                values = Ptr[stored](unsafe_from_address=Int(target))
            else:
                if len(scratch) < count:
                    scratch = List[Scalar[stored]](unsafe_uninit_length=count)
                values = Ptr[stored](
                    unsafe_from_address=Int(scratch.unsafe_ptr())
                )
            var bytes = BytePtr(unsafe_from_address=Int(values))
            var limit = count * size
            var n_packed = Int(entry[unsafe_offset=1])
            var place = Int(entry[unsafe_offset=0])
            var source = _bytes(packed).unsafe_offset(place - start)
            if memory != 0:
                source = BytePtr(unsafe_from_address=memory + place)
            var n = -1
            if packing.compression == LZW:
                n = unpack_lzw(source, n_packed, bytes, limit, lzw)
            elif packing.compression == NONE:
                if memory != 0:
                    _convert(
                        Ptr[stored](unsafe_from_address=Int(source)),
                        values,
                        count,
                    )
                    n = limit
                elif read_bytes(fd, start, limit, bytes):
                    n = limit
            else:
                n = inflater.unpack(source, n_packed, bytes, limit)
            if n != limit:
                return strip
            comptime if size > 1:
                if packing.swap:
                    _swap(values, count)
            if packing.differences:
                _add_up(values, count, packing.width)
            comptime if not is_direct:
                _convert(values, target, count)
        i = after
    _ = packed^  # used by address only: keep them alive until here
    _ = scratch^
    return -1


def pack_strips[
    P: Packer
](
    mut packer: P,
    source: BytePtr,
    size: Int,
    strip_size: Int,
    into: BytePtr,
    sizes: I64Ptr,
) -> Int:
    """Pack `size` bytes as strips of `strip_size`, of which the last may be less.

    They follow each other in `into`. Returns the bytes of all; `sizes` gets those
    of each.
    """
    var at = 0
    var strip = 0
    for first in range(0, size, strip_size):
        var n = packer.pack(
            source.unsafe_offset(first),
            min(strip_size, size - first),
            into.unsafe_offset(at),
        )
        sizes[unsafe_offset=strip] = Int64(n)
        strip += 1
        at += n
    return at


def read_bytes(fd: Int, offset: Int, count: Int, into: BytePtr) -> Bool:
    """Read `count` bytes from `offset` of a file; False if they aren't there.
    """
    var done = 0
    while done < count:
        var n = external_call["pread", Int](
            Int32(fd), into.unsafe_offset(done), count - done, offset + done
        )
        if n <= 0:
            return False
        done += n
    return True


def write_bytes(fd: Int, offset: Int, count: Int, source: BytePtr) -> Bool:
    """Write `count` bytes at `offset` of a file; False if that failed."""
    var done = 0
    while done < count:
        var n = external_call["pwrite", Int](
            Int32(fd), source.unsafe_offset(done), count - done, offset + done
        )
        if n <= 0:
            return False
        done += n
    return True


def _bytes(mut buffer: List[UInt8]) -> BytePtr:
    return BytePtr(unsafe_from_address=Int(buffer.unsafe_ptr()))


def _swap[dtype: DType](values: Ptr[dtype], count: Int):
    """Turn around the bytes of each value."""
    comptime bits = _unsigned[dtype]()
    var raw = Ptr[bits](unsafe_from_address=Int(values))
    for i in range(count):
        raw[unsafe_offset=i] = byte_swap(raw[unsafe_offset=i])


def _add_up[dtype: DType](values: Ptr[dtype], count: Int, width: Int):
    """Sum along rows, as integers that wrap around: the values that
    differences are of."""
    comptime bits = _unsigned[dtype]()
    var raw = Ptr[bits](unsafe_from_address=Int(values))
    for row in range(0, count, width):
        var value = raw[unsafe_offset=row]
        for i in range(row + 1, row + width):
            value += raw[unsafe_offset=i]
            raw[unsafe_offset=i] = value


def _unsigned[dtype: DType]() -> DType:
    """The unsigned integer as wide as a type."""
    comptime size = size_of[Scalar[dtype]]()
    if size == 1:
        return DType.uint8
    elif size == 2:
        return DType.uint16
    elif size == 4:
        return DType.uint32
    return DType.uint64


def _convert[
    stored: DType, dtype: DType
](source: Ptr[stored], into: Ptr[dtype], n: Int):
    var i = 0
    while i + WIDTH <= n:
        into.unsafe_offset(i).unsafe_store(
            source.unsafe_offset(i).unsafe_load[width=WIDTH]().cast[dtype]()
        )
        i += WIDTH
    while i < n:
        into[unsafe_offset=i] = source[unsafe_offset=i].cast[dtype]()
        i += 1
