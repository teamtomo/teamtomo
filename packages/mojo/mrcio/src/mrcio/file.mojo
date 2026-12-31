"""`MRCFile`, to read a file, and `write_mrc`, to write one."""

from std.math import isnan, sqrt
from std.sys import size_of

from .arrays import Ptr, Statistics, write_bytes, write_values, BytePtr
from .files import descriptor, read_parallel
from .header import (
    HEADER_SIZE,
    IMAGE_STACK,
    VOLUME,
    HeaderWriter,
    MRCHeader,
)


struct MRCArray[dtype: DType](Copyable, Movable, Sized):
    """Sections of one shape, in one block of memory: section, row, column."""

    var data: List[Scalar[Self.dtype]]
    var n_sections: Int
    var height: Int
    var width: Int

    def __init__(
        out self,
        var data: List[Scalar[Self.dtype]],
        n_sections: Int,
        height: Int,
        width: Int,
    ) raises:
        if len(data) != n_sections * height * width:
            raise Error(
                len(data),
                " values are not ",
                n_sections,
                " x ",
                height,
                " x ",
                width,
            )
        self.data = data^
        self.n_sections = n_sections
        self.height = height
        self.width = width

    def __len__(self) -> Int:
        return self.n_sections

    def __getitem__(
        ref self, section: Int, row: Int, column: Int
    ) -> ref[self.data[0]] Scalar[Self.dtype]:
        assert (
            0 <= section < self.n_sections
            and 0 <= row < self.height
            and 0 <= column < self.width
        ), "voxel out of range"
        return self.data[(section * self.height + row) * self.width + column]

    def section(
        ref self, index: Int
    ) -> Span[Scalar[Self.dtype], origin_of(self.data[0])]:
        """The values of one section, row by row."""
        var size = self.height * self.width
        return Span(self.data)[index * size : (index + 1) * size]


struct MRCFile(Copyable, Movable, Writable):
    """An MRC file, of which only the header is read at first.

    var mrc = MRCFile("tomogram.mrc")
    print(mrc.header.pixel_size[2])
    var volume = mrc.read()  # float32
    """

    var path: String
    var header: MRCHeader

    def __init__(out self, path: String) raises:
        self.path = path
        try:
            with open(path, "r") as file:
                self.header = MRCHeader(file.read_bytes(HEADER_SIZE))
        except error:
            raise Error(path, ": ", error)

    def read[
        dtype: DType = DType.float32
    ](
        self,
        start: Int = 0,
        stop: Optional[Int] = None,
        *,
        threads: Optional[Int] = None,
    ) raises -> MRCArray[dtype]:
        """Read sections `start` to `stop`: by default, all.

        Parameters:
            dtype: The type to read them as: float32, or the type that they are
                stored as, `header.dtype()`.

        Args:
            start: The first section.
            stop: The section after the last.
            threads: At most this many threads read; by default, one per physical
                core up to 16.
        """
        ref h = self.header
        var last = stop.or_else(h.n_sections)
        if not 0 <= start <= last <= h.n_sections:
            raise Error(
                "sections ",
                start,
                " to ",
                last,
                " are not in ",
                self.path,
                ", which has ",
                h.n_sections,
            )
        var stored: DType
        try:
            stored = h.dtype()
        except error:
            raise Error(self.path, ": ", error)
        if stored == DType.int8:
            return self._read[DType.int8, dtype](start, last, threads)
        elif stored == DType.uint8:
            return self._read[DType.uint8, dtype](start, last, threads)
        elif stored == DType.int16:
            return self._read[DType.int16, dtype](start, last, threads)
        elif stored == DType.uint16:
            return self._read[DType.uint16, dtype](start, last, threads)
        elif stored == DType.float16:
            return self._read[DType.float16, dtype](start, last, threads)
        return self._read[DType.float32, dtype](start, last, threads)

    def _read[
        stored: DType, dtype: DType
    ](self, start: Int, stop: Int, threads: Optional[Int]) raises -> MRCArray[
        dtype
    ]:
        comptime if stored != dtype and dtype != DType.float32:
            raise Error(self.path, " holds ", stored, ", not ", dtype)
        else:
            ref h = self.header
            var size = h.height * h.width
            var values = read_parallel[stored, dtype](
                self.path,
                h.data_offset() + start * size * size_of[Scalar[stored]](),
                (stop - start) * size,
                h.big_endian,
                threads,
            )
            return MRCArray(values^, stop - start, h.height, h.width)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "MRCFile(",
            self.path,
            ": ",
            self.header.n_sections,
            " x ",
            self.header.height,
            " x ",
            self.header.width,
            ", mode ",
            self.header.mode,
            ")",
        )


def _mode[dtype: DType]() -> Int:
    comptime if dtype == DType.int8:
        return 0
    elif dtype == DType.int16:
        return 1
    elif dtype == DType.float32:
        return 2
    elif dtype == DType.uint16:
        return 6
    else:
        comptime assert (
            dtype == DType.float16
        ), "MRC files hold int8, int16, uint16, float16 or float32"
        return 12


def write_mrc[
    dtype: DType
](
    path: String,
    array: MRCArray[dtype],
    *,
    pixel_size: Float64 = 0,
    image_stack: Bool = False,
) raises:
    """Write a volume, or a stack of images, to a file, replacing it.

    Args:
        path: The file.
        array: The sections.
        pixel_size: The size of a voxel, or a pixel, in Angstroms.
        image_stack: Whether the sections are images, rather than of a volume.
    """
    if len(array.data) == 0:
        raise Error("an MRC file can't be empty")
    var count = len(array.data)
    var source = Ptr[dtype](unsafe_from_address=Int(array.data.unsafe_ptr()))
    var depth = 1 if image_stack else array.n_sections
    var header = HeaderWriter()
    var grid: List[Int] = [array.width, array.height, depth]
    header.put(0, array.width)
    header.put(4, array.height)
    header.put(8, array.n_sections)
    header.put(12, _mode[dtype]())
    for i in range(3):
        header.put(28 + 4 * i, grid[i])
        header.put(40 + 4 * i, Float64(grid[i]) * pixel_size)
        header.put(52 + 4 * i, 90.0)
        header.put(64 + 4 * i, i + 1)
    header.put(88, IMAGE_STACK if image_stack else VOLUME)
    header.put(108, 20141)  # the version of the format
    header.put(208, "MAP DD")  # and that it is little-endian
    header.put(220, 1)
    header.put(224, String("Written by mrcio").ascii_ljust(80))

    with open(path, "w") as file:
        var fd = descriptor(file)
        # differences from a value of the array keep the digits of the deviations
        var centre = array.data[0].cast[DType.float64]()
        if isnan(centre):
            centre = 0
        var done, total = write_values(fd, HEADER_SIZE, count, source, centre)
        var difference = total.sum / Float64(count)
        var variance = total.squares / Float64(count) - difference * difference
        header.put(76, total.minimum)
        header.put(80, total.maximum)
        header.put(84, centre + difference)
        header.put(
            216, variance if isnan(variance) else sqrt(max(variance, 0.0))
        )
        # last, so that a file that is cut short is not taken for a whole one
        var bytes = BytePtr(unsafe_from_address=Int(header.raw.unsafe_ptr()))
        done = done and write_bytes(fd, 0, HEADER_SIZE, bytes)
        _ = header^  # used by address only: keep it alive until here
        if not done:
            raise Error("could not write ", path)
