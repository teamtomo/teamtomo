"""`DMFile`: the images of a file, and its tags."""

from std.os import SEEK_END
from std.sys import size_of

from .files import descriptor, read_parallel
from .tags import TagReader, Tags


struct DMArray[dtype: DType](Copyable, Movable, Sized):
    """Images of one shape, in one block of memory: image, row, column."""

    var data: List[Scalar[Self.dtype]]
    var n_images: Int
    var height: Int
    var width: Int

    def __init__(
        out self,
        var data: List[Scalar[Self.dtype]],
        n_images: Int,
        height: Int,
        width: Int,
    ):
        self.data = data^
        self.n_images = n_images
        self.height = height
        self.width = width

    def __len__(self) -> Int:
        return self.n_images

    def __getitem__(
        ref self, image: Int, row: Int, column: Int
    ) -> ref[self.data[0]] Scalar[Self.dtype]:
        assert (
            0 <= image < self.n_images
            and 0 <= row < self.height
            and 0 <= column < self.width
        ), "pixel out of range"
        return self.data[(image * self.height + row) * self.width + column]


struct DMImage(Copyable, Movable):
    """An image, or a stack of them, as the tags describe it.

    Values per axis are in the order of the axes of the data, slowest first: for
    an image y, x.
    """

    var index: Int  # its tags start with `ImageList.<index>.`
    var name: String
    var shape: List[Int]
    var data_type: Int  # DigitalMicrograph's number for the type
    var pixel_size: List[Float64]  # in `units`
    var units: List[String]
    var is_thumbnail: Bool
    var offset: Int  # the byte that the data starts at

    def __init__(out self, tags: Tags, index: Int) raises:
        var here = String("ImageList.", index, ".")
        self.index = index
        self.name = String()
        if here + "Name" in tags:
            self.name = tags.string(here + "Name")
        self.data_type = tags.int(here + "ImageData.DataType")
        self.shape = List[Int]()
        self.pixel_size = List[Float64]()
        self.units = List[String]()
        var sizes = here + "ImageData.Dimensions."
        var calibrations = here + "ImageData.Calibrations.Dimension."
        var n_axes = 0
        while String(sizes, n_axes) in tags:
            n_axes += 1
        for axis in reversed(range(n_axes)):
            var calibration = String(calibrations, axis)
            self.shape.append(tags.int(String(sizes, axis)))
            self.pixel_size.append(
                tags.float(calibration + ".Scale") if calibration + ".Scale"
                in tags else 1
            )
            self.units.append(
                tags.string(calibration + ".Units") if calibration + ".Units"
                in tags else ""
            )
        self.is_thumbnail = False
        var data = tags.array(here + "ImageData.Data")
        self.offset = data.offset
        # checked one by one: a damaged file's product could wrap around
        var n_values = 1
        for size in self.shape:
            if size < 1 or size > data.size * data.value_bytes // n_values:
                raise Error("damaged: an image has fewer values than its shape")
            n_values *= size
        var width = self._value_bytes()
        if width > 0 and n_values * width != data.size * data.value_bytes:
            raise Error("damaged: an image's shape is not that of its data")

    def dtype(self) raises -> DType:
        """The type that the values are stored as."""
        if self.data_type == 1:
            return DType.int16
        elif self.data_type == 2:
            return DType.float32
        elif self.data_type == 6 or self.data_type == 14:
            return DType.uint8
        elif self.data_type == 7:
            return DType.int32
        elif self.data_type == 9:
            return DType.int8
        elif self.data_type == 10:
            return DType.uint16
        elif self.data_type == 11:
            return DType.uint32
        elif self.data_type == 12:
            return DType.float64
        raise Error(
            "images of DigitalMicrograph's type ",
            self.data_type,
            " can't be read",
        )

    def _value_bytes(self) -> Int:
        """The bytes of a value, or 0 for a type that can't be read."""
        if self.data_type in (6, 9, 14):
            return 1
        elif self.data_type in (1, 10):
            return 2
        elif self.data_type in (2, 7, 11):
            return 4
        return 8 if self.data_type == 12 else 0


struct DMFile(Copyable, Movable, Writable):
    """A DM3 or DM4 file, of which only the tags are read at first.

    var dm = DMFile("gain.dm4")
    print(dm.image().pixel_size[1], dm.image().units[1])
    var gain = dm.read()  # float32
    var voltage = dm.tags.float(
        "ImageList.1.ImageTags.Microscope Info.Voltage"
    )
    """

    var path: String
    var version: Int  # 3 or 4
    var images: List[DMImage]  # with thumbnails
    var tags: Tags
    var big_endian: Bool

    def __init__(out self, path: String) raises:
        self.path = path
        self.images = List[DMImage]()
        try:
            with open(path, "r") as file:
                var size = Int(file.seek(0, SEEK_END))
                var reader = TagReader(descriptor(file), size)
                reader.read()
                self.version = reader.version
                self.big_endian = reader.big_endian
                self.tags = reader.tags.copy()
            var index = 0
            while String("ImageList.", index, ".ImageData.Data") in self.tags:
                self.images.append(DMImage(self.tags, index))
                index += 1
            var i = 0
            while String("Thumbnails.", i, ".ImageIndex") in self.tags:
                var of = self.tags.int(String("Thumbnails.", i, ".ImageIndex"))
                if len(self.images) > 1 and 0 <= of < len(self.images):
                    self.images[of].is_thumbnail = True
                i += 1
        except error:
            raise Error(path, ": ", error)

    def image(ref self) raises -> ref[self.images[0]] DMImage:
        """The first image that is not a thumbnail."""
        for i in range(len(self.images)):
            if not self.images[i].is_thumbnail:
                return self.images[i]
        raise Error(self.path, " holds no image")

    def read[
        dtype: DType = DType.float32
    ](
        self,
        image: Optional[Int] = None,
        *,
        threads: Optional[Int] = None,
    ) raises -> DMArray[dtype]:
        """Read the data of an image: rows from the top in DigitalMicrograph.

        Parameters:
            dtype: The type to read it as: float32, or the type that it is stored
                as, `DMImage.dtype()`.

        Args:
            image: Which of `images`: by default, the first that is not a
                thumbnail.
            threads: At most this many threads read; by default, one per physical
                core up to 16.
        """
        var chosen: DMImage
        if image:
            if not 0 <= image.value() < len(self.images):
                raise Error(self.path, " has no image ", image.value())
            chosen = self.images[image.value()].copy()
        else:
            chosen = self.image().copy()
        var stored: DType
        try:
            stored = chosen.dtype()
        except error:
            raise Error(self.path, ": ", error)
        if stored == DType.int8:
            return self._read[DType.int8, dtype](chosen, threads)
        elif stored == DType.uint8:
            return self._read[DType.uint8, dtype](chosen, threads)
        elif stored == DType.int16:
            return self._read[DType.int16, dtype](chosen, threads)
        elif stored == DType.uint16:
            return self._read[DType.uint16, dtype](chosen, threads)
        elif stored == DType.int32:
            return self._read[DType.int32, dtype](chosen, threads)
        elif stored == DType.uint32:
            return self._read[DType.uint32, dtype](chosen, threads)
        elif stored == DType.float64:
            return self._read[DType.float64, dtype](chosen, threads)
        return self._read[DType.float32, dtype](chosen, threads)

    def _read[
        stored: DType, dtype: DType
    ](self, image: DMImage, threads: Optional[Int]) raises -> DMArray[dtype]:
        comptime if stored != dtype and dtype != DType.float32:
            raise Error(self.path, " holds ", stored, ", not ", dtype)
        else:
            var n_axes = len(image.shape)
            var width = image.shape[n_axes - 1] if n_axes > 0 else 1
            var height = image.shape[n_axes - 2] if n_axes > 1 else 1
            var n_images = 1
            for axis in range(n_axes - 2):
                n_images *= image.shape[axis]
            var values = read_parallel[stored, dtype](
                self.path,
                image.offset,
                n_images * height * width,
                self.big_endian,
                threads,
            )
            return DMArray(values^, n_images, height, width)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("DMFile(", self.path, ": ", len(self.images), " images)")
