"""The 1024 bytes that an MRC file starts with."""

from std.bit import byte_swap
from std.memory import bitcast

comptime HEADER_SIZE = 1024
comptime IMAGE_STACK = 0
comptime VOLUME = 1
comptime IMOD_STAMP = 1146047817


struct MRCHeader(Copyable, Movable):
    """What an MRC file says about its data. Lengths are in Angstroms."""

    var width: Int
    var height: Int
    var n_sections: Int
    var mode: Int  # how the values are stored
    var space_group: Int  # 0: a stack of images, 1: a volume, 401: of volumes
    var sections_per_volume: Int
    var pixel_size: List[Float64]  # along z, y and x: 0 if it isn't set
    var origin: List[Float64]  # along z, y and x
    var minimum: Float64
    var maximum: Float64
    var mean: Float64
    var rms: Float64
    var labels: List[String]
    var extended_type: String
    var extended_size: Int  # bytes between the header and the data
    var big_endian: Bool
    var unsigned_bytes: Bool  # whether the values of mode 0 are uint8

    def __init__(out self, raw: List[UInt8]) raises:
        """Read a header from its bytes."""
        if len(raw) < HEADER_SIZE:
            raise Error("not an MRC file: it is shorter than an MRC header")
        self.big_endian = _is_big_endian(raw)
        var big = self.big_endian
        self.width = _int(raw, 0, big)
        self.height = _int(raw, 4, big)
        self.n_sections = _int(raw, 8, big)
        self.mode = _int(raw, 12, big)
        self.space_group = _int(raw, 88, big)
        self.sections_per_volume = _int(raw, 36, big)
        self.extended_size = _int(raw, 92, big)
        if (
            min(self.width, min(self.height, self.n_sections)) < 1
            or self.extended_size < 0
        ):
            raise Error("not an MRC file: it has no size")
        # which of x, y and z (1, 2, 3) the sections, rows and columns are
        var axes: List[Int] = [
            _int(raw, 72, big),
            _int(raw, 68, big),
            _int(raw, 64, big),
        ]
        if not (1 in axes and 2 in axes and 3 in axes):
            axes = [3, 2, 1]
        self.pixel_size = List[Float64]()
        self.origin = List[Float64]()
        for axis in axes:
            var intervals = _int(raw, 28 + 4 * (axis - 1), big)
            var length = _float(raw, 40 + 4 * (axis - 1), big)
            self.pixel_size.append(
                length / Float64(intervals) if intervals > 0 else 0
            )
            self.origin.append(_float(raw, 196 + 4 * (axis - 1), big))
        self.minimum = _float(raw, 76, big)
        self.maximum = _float(raw, 80, big)
        self.mean = _float(raw, 84, big)
        self.rms = _float(raw, 216, big)
        self.extended_type = _text(raw, 104, 4)
        self.labels = List[String]()
        for i in range(max(0, min(10, _int(raw, 220, big)))):
            self.labels.append(_text(raw, 224 + 80 * i, 80))
        # IMOD's older files hold unsigned bytes, and say so
        self.unsigned_bytes = (
            _int(raw, 152, big) == IMOD_STAMP and _int(raw, 156, big) & 1 == 0
        )

    def dtype(self) raises -> DType:
        """The type that the values are stored as."""
        if self.mode == 0:
            return DType.uint8 if self.unsigned_bytes else DType.int8
        elif self.mode == 1:
            return DType.int16
        elif self.mode == 2:
            return DType.float32
        elif self.mode == 6:
            return DType.uint16
        elif self.mode == 12:
            return DType.float16
        raise Error("data of MRC mode ", self.mode, " can't be read")

    def data_offset(self) -> Int:
        """The byte that the data starts at."""
        return HEADER_SIZE + self.extended_size


def _is_big_endian(raw: List[UInt8]) raises -> Bool:
    """The byte order in which the header makes sense.

    The machine stamp says it, but some programs write a wrong one: it only
    decides when the mode, and which axes are the columns, are possible in both.
    """
    var little = _is_possible(raw, False)
    var big = _is_possible(raw, True)
    if not little and not big:
        raise Error(
            "not an MRC file, or one of an unknown mode (",
            _int(raw, 12, False),
            ")",
        )
    return raw[212] == 0x11 if little and big else big


def _is_possible(raw: List[UInt8], big: Bool) -> Bool:
    var mode = _int(raw, 12, big)
    var columns = _int(raw, 64, big)
    return 0 <= columns <= 3 and (0 <= mode <= 4 or mode in (6, 12, 101))


def _bits(raw: List[UInt8], at: Int, big: Bool) -> UInt32:
    var bits = UInt32(0)
    for i in range(4):
        bits = bits << 8 | UInt32(raw[at + (i if big else 3 - i)])
    return bits


def _int(raw: List[UInt8], at: Int, big: Bool) -> Int:
    return Int(bitcast[DType.int32](_bits(raw, at, big)))


def _float(raw: List[UInt8], at: Int, big: Bool) -> Float64:
    return Float64(bitcast[DType.float32](_bits(raw, at, big)))


def _text(raw: List[UInt8], at: Int, size: Int) -> String:
    """ASCII text, that ends at a NUL or where only blanks follow."""
    var text = String()
    for i in range(at, at + size):
        if raw[i] == 0:
            break
        text += chr(Int(raw[i]))
    return String(text.rstrip())


struct HeaderWriter(Movable):
    """The bytes of a new header, little-endian."""

    var raw: List[UInt8]

    def __init__(out self):
        self.raw = List[UInt8](length=HEADER_SIZE, fill=0)

    def put(mut self, at: Int, value: Int):
        self._put_bits(at, bitcast[DType.uint32](Int32(value)))

    def put(mut self, at: Int, value: Float64):
        self._put_bits(at, bitcast[DType.uint32](Float32(value)))

    def put(mut self, at: Int, text: String):
        var bytes = text.as_bytes()
        for i in range(len(bytes)):
            self.raw[at + i] = bytes[i]

    def _put_bits(mut self, at: Int, bits: UInt32):
        for i in range(4):
            self.raw[at + i] = UInt8((bits >> UInt32(8 * i)) & 255)
