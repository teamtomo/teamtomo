"""Reading parts of a file into memory."""

from std.math import ceildiv
from std.os import SEEK_END, SEEK_SET

from max.algorithm import parallelize

# the decoder loads up to 8 bytes at a time, from any byte of a frame
comptime PADDING = 16
comptime CHUNK = 8 * 1024 * 1024
comptime READERS = 8


def read_span(path: String, start: Int, stop: Int) raises -> List[UInt8]:
    """Bytes `start` to `stop` of a file, and `PADDING` zeros after them.

    Read in chunks on several threads: a large movie is mostly waited for.
    """
    var size = stop - start
    var buffer = List[UInt8](unsafe_uninit_length=size + PADDING)
    for i in range(size, size + PADDING):
        buffer[i] = 0
    var n_chunks = ceildiv(size, CHUNK)
    var failed = List[Bool](length=n_chunks, fill=False)
    var bytes = buffer.unsafe_ptr()
    var failures = failed.unsafe_ptr()

    def read_chunk(
        i: Int,
    ) {imm path, imm start, imm size, imm bytes, imm failures}:
        var first = i * CHUNK
        var n = min(CHUNK, size - first)
        try:
            _read_exactly(
                path,
                start + first,
                Span(unsafe_ptr=bytes.unsafe_offset(first), length=n),
            )
        except:
            failures[unsafe_offset=i] = True

    parallelize(read_chunk, n_chunks, min(READERS, max(n_chunks, 1)))
    for i in range(n_chunks):
        if failed[i]:
            raise Error("could not read ", path, ": unexpected end of file")
    return buffer^


def _read_exactly(
    path: String, start: Int, into: Span[mut=True, UInt8, _]
) raises:
    with open(path, "r") as file:
        _ = file.seek(start, SEEK_SET)
        var done = 0
        while done < len(into):
            var n = file.read(into[done:])
            if n <= 0:
                raise Error("unexpected end of file")
            done += n


struct FileWindow(Movable):
    """A file read through a window that moves to the bytes asked for."""

    var path: String
    var size: Int
    var bytes: List[UInt8]  # of the file, from `start` on, and the padding
    var start: Int

    comptime WINDOW = 4096

    def __init__(out self, path: String, *, whole: Bool) raises:
        """Open a file, reading it `whole` or as needed."""
        self.path = path
        with open(path, "r") as file:
            self.size = Int(file.seek(0, SEEK_END))
        self.start = 0
        self.bytes = read_span(path, 0, self.size) if whole else List[UInt8]()

    def locate(mut self, offset: Int, count: Int) raises -> Int:
        """Where bytes `offset` to `offset + count` of the file are in `bytes`.
        """
        if offset < 0 or count < 0 or offset > self.size - count:
            raise Error(self.path, " is truncated or not a TIFF file")
        var held = len(self.bytes) - PADDING
        if offset < self.start or offset + count > self.start + held:
            var stop = min(self.size, offset + max(count, Self.WINDOW))
            self.bytes = read_span(self.path, offset, stop)
            self.start = offset
        return offset - self.start

    def uint(mut self, offset: Int, width: Int, big_endian: Bool) raises -> Int:
        """The unsigned integer of `width` bytes at `offset` in the file."""
        var at = self.locate(offset, width)
        var value = 0
        for i in range(width):
            var byte = self.bytes[at + (i if big_endian else width - 1 - i)]
            value = value << 8 | Int(byte)
        return value
