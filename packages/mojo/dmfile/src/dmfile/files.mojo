"""Reading an array from a file on several threads.

This file is the same in the packages `mrcio` and `dmfile`.
"""

from std.math import ceildiv
from std.sys import num_physical_cores, size_of

from max.algorithm import parallelize

from .arrays import Ptr, read_values

comptime CHUNK = 4 * 1024 * 1024  # bytes
comptime MAX_THREADS = 16


def descriptor(file: FileHandle) -> Int:
    """The number by which the system knows an open file."""
    return Int(file._get_raw_fd()._value)


def read_parallel[
    stored: DType, dtype: DType
](
    path: String, offset: Int, count: Int, swap: Bool, threads: Optional[Int]
) raises -> List[Scalar[dtype]]:
    """Read `count` values of type `stored`, at byte `offset`, as `dtype`.

    Args:
        path: The file.
        offset: The byte that the first value starts at.
        count: How many values.
        swap: Whether the bytes of each value are in the other order than here.
        threads: At most this many; by default, one per physical core up to 16.
    """
    if threads and threads.value() < 1:
        raise Error("threads must be at least 1, not ", threads.value())
    comptime size = size_of[Scalar[stored]]()
    var values = List[Scalar[dtype]](unsafe_uninit_length=count)
    var into = Ptr[dtype](unsafe_from_address=Int(values.unsafe_ptr()))
    var per_chunk = CHUNK // size
    var n_chunks = ceildiv(count, per_chunk)
    var missing = List[Bool](length=n_chunks, fill=False)
    var is_missing = missing.unsafe_ptr()
    with open(path, "r") as file:
        var fd = descriptor(file)

        def read_chunk(
            i: Int,
        ) {
            imm fd,
            imm offset,
            imm count,
            imm swap,
            imm per_chunk,
            imm into,
            imm is_missing,
        }:
            var first = i * per_chunk
            var n = min(per_chunk, count - first)
            if not read_values[stored, dtype](
                fd, offset + first * size, n, swap, into.unsafe_offset(first)
            ):
                is_missing[unsafe_offset=i] = True

        var workers = threads.or_else(min(MAX_THREADS, num_physical_cores()))
        if workers == 1 or n_chunks <= 1:
            for i in range(n_chunks):
                read_chunk(i)
        else:
            parallelize(read_chunk, n_chunks, min(workers, n_chunks))
    for i in range(n_chunks):
        if missing[i]:
            raise Error(path, ": the file ends before its data does")
    return values^
