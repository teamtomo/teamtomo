"""Reading a file into memory, on several threads."""

from std.math import ceildiv
from std.os import SEEK_END, SEEK_SET

from max.algorithm import parallelize

comptime CHUNK = 4 * 1024 * 1024
comptime READERS = 8
comptime PADDING = 16  # zeros after the text, which the parsers may look at


def read_file(path: String) raises -> List[UInt8]:
    """The bytes of a file, and `PADDING` zeros after them."""
    var size: Int
    with open(path, "r") as file:
        size = Int(file.seek(0, SEEK_END))
    var text = List[UInt8](unsafe_uninit_length=size + PADDING)
    for i in range(size, size + PADDING):
        text[i] = 0
    var n_chunks = ceildiv(size, CHUNK)
    var failed = List[Bool](length=n_chunks, fill=False)
    var bytes = text.unsafe_ptr()
    var failures = failed.unsafe_ptr()

    def read_chunk(i: Int) {imm path, imm size, imm bytes, imm failures}:
        var first = i * CHUNK
        var count = min(CHUNK, size - first)
        try:
            with open(path, "r") as file:
                _ = file.seek(first, SEEK_SET)
                var into = Span(
                    unsafe_ptr=bytes.unsafe_offset(first), length=count
                )
                var done = 0
                while done < count:
                    var n = file.read(into[done:])
                    if n <= 0:
                        failures[unsafe_offset=i] = True
                        return
                    done += n
        except:
            failures[unsafe_offset=i] = True

    if n_chunks == 1:
        read_chunk(0)
    elif n_chunks > 1:
        parallelize(read_chunk, n_chunks, min(READERS, n_chunks))
    for failure in failed:
        if failure:
            raise Error("could not read ", path)
    return text^
