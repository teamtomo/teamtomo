"""Reading and writing ranges of an array in a file, converting on the way.

Each function moves one range of values, with positioned reads and writes, so any
number of threads can work on one file descriptor at once. A range is read
directly to where it belongs if it needs no conversion, and through a small buffer,
that stays in cache, if it does: either way the values pass through memory once.

This file is the same in the packages `mrcio` and `dmfile`.
"""

from std.bit import byte_swap
from std.ffi import external_call
from std.math import isnan
from std.sys import size_of

comptime BytePtr = Pointer[UInt8, UntrackedOrigin[mut=True]]
comptime Ptr[dtype: DType] = Pointer[Scalar[dtype], UntrackedOrigin[mut=True]]

comptime BUFFER = 128 * 1024  # bytes written at a time
# Each read from a network disk is a request: smaller ones take longer there.
comptime READ_BUFFER = 1024 * 1024  # bytes
comptime WIDTH = 16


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


def read_values[
    stored: DType, dtype: DType
](fd: Int, offset: Int, count: Int, swap: Bool, into: Ptr[dtype]) -> Bool:
    """Read `count` values of type `stored`, at byte `offset`, as `dtype`.

    Args:
        fd: The file.
        offset: The byte that the first value starts at.
        count: How many values.
        swap: Whether the bytes of each value are in the other order than here.
        into: Where the values go.

    Returns:
        False if the file ends before the values do, or can't be read.
    """
    comptime size = size_of[Scalar[stored]]()
    comptime if stored == dtype:
        if not swap or size == 1:
            var bytes = BytePtr(unsafe_from_address=Int(into))
            return read_bytes(fd, offset, count * size, bytes)
    var buffer = List[Scalar[stored]](
        unsafe_uninit_length=min(count, READ_BUFFER // size)
    )
    var values = Ptr[stored](unsafe_from_address=Int(buffer.unsafe_ptr()))
    var bytes = BytePtr(unsafe_from_address=Int(values))
    var done = 0
    var complete = True
    while done < count:
        var n = min(count - done, READ_BUFFER // size)
        if not read_bytes(fd, offset + done * size, n * size, bytes):
            complete = False
            break
        if swap:
            _convert[stored, dtype, True](values, into.unsafe_offset(done), n)
        else:
            _convert[stored, dtype, False](values, into.unsafe_offset(done), n)
        done += n
    _ = buffer^  # used by address only: keep it alive until here
    return complete


@always_inline
def _convert[
    stored: DType, dtype: DType, swap: Bool
](source: Ptr[stored], into: Ptr[dtype], n: Int):
    var i = 0
    while i + WIDTH <= n:
        var v = source.unsafe_offset(i).unsafe_load[width=WIDTH]()
        into.unsafe_offset(i).unsafe_store(_swapped[swap](v).cast[dtype]())
        i += WIDTH
    while i < n:
        var v = source.unsafe_offset(i).unsafe_load[width=1]()
        into.unsafe_offset(i).unsafe_store(_swapped[swap](v).cast[dtype]())
        i += 1


@always_inline
def _swapped[
    swap: Bool, dtype: DType, width: SIMDLength
](v: SIMD[dtype, width]) -> SIMD[dtype, width]:
    comptime if not swap or size_of[Scalar[dtype]]() == 1:
        return v
    elif dtype.is_floating_point():
        return SIMD[dtype, width](from_bits=byte_swap(v.to_bits()))
    else:
        return byte_swap(v)


struct Statistics(ImplicitlyCopyable, Movable):
    """The extremes of some values, and the sums of them and of their squares.
    """

    var minimum: Float64
    var maximum: Float64
    var sum: Float64
    var squares: Float64  # of the differences from `centre`

    def __init__(out self):
        """Of no values."""
        self.minimum = Float64.max
        self.maximum = Float64.min
        self.sum = 0
        self.squares = 0


def write_values[
    dtype: DType
](
    fd: Int, offset: Int, count: Int, source: Ptr[dtype], centre: Float64
) -> Tuple[Bool, Statistics]:
    """Write `count` values at byte `offset`, and find their statistics.

    The sums are of the differences from `centre`, a value near the mean: they
    lose no digits when the mean is much larger than the deviations. All
    statistics are NaN if a value is.
    """
    comptime size = size_of[Scalar[dtype]]()
    var total = Statistics()
    var done = 0
    while done < count:
        var n = min(count - done, BUFFER // size)
        var values = source.unsafe_offset(done)
        _add_statistics(values, n, centre, total)
        var bytes = BytePtr(unsafe_from_address=Int(values))
        if not write_bytes(fd, offset + done * size, n * size, bytes):
            return False, total
        done += n
    return True, total


@always_inline
def _add_statistics[
    dtype: DType
](source: Ptr[dtype], n: Int, centre: Float64, mut total: Statistics):
    comptime Doubles = SIMD[DType.float64, WIDTH]
    # CPUs convert float16 to float32 in hardware, and do little else with it
    comptime wide = DType.float32 if dtype == DType.float16 else dtype
    var smallest = SIMD[wide, WIDTH](source[].cast[wide]())
    var largest = smallest
    var sums = Doubles(0)
    var squares = Doubles(0)
    var i = 0
    while i + WIDTH <= n:
        var v = source.unsafe_offset(i).unsafe_load[width=WIDTH]().cast[wide]()
        smallest = min(smallest, v)
        largest = max(largest, v)
        var d = v.cast[DType.float64]() - centre
        sums += d
        squares += d * d
        i += WIDTH
    var low = smallest.reduce_min().cast[DType.float64]()
    var high = largest.reduce_max().cast[DType.float64]()
    var sum = sums.reduce_add()
    var square = squares.reduce_add()
    while i < n:
        var v = source[unsafe_offset=i].cast[wide]().cast[DType.float64]()
        low = min(low, v)
        high = max(high, v)
        sum += v - centre
        square += (v - centre) * (v - centre)
        i += 1
    # min and max may drop a NaN, the squares can't
    if isnan(square):
        low = square
        high = square
    total.minimum = low if isnan(low) else min(total.minimum, low)
    total.maximum = high if isnan(high) else max(total.maximum, high)
    total.sum += sum
    total.squares += square
