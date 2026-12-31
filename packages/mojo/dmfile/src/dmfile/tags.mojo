"""The tags of a DM file: a tree of named values.

A DM3 or DM4 file is a header and one group of tags. A group holds tags, each
with a name, that may be empty, and that are groups or data in turn. All that
describes the tree is big-endian; the data has a byte order of its own, given in
the header. The two versions differ in the width of sizes and counts, 4 or 8
bytes, and in that a DM4 tag says how many bytes it takes.
"""

from std.memory import bitcast
from std.utils import Variant

from .arrays import BytePtr, read_bytes
from .files import descriptor

comptime GROUP = 20
comptime DATA = 21
comptime STRUCT = 15
comptime STRING = 18
comptime ARRAY = 20
comptime UINT16 = 4
comptime LARGE = 64 * 1024  # bytes: longer text is left in the file
comptime LONGEST_DESCRIPTION = 4096
comptime DEEPEST = 256  # groups in groups


@fieldwise_init
struct ArrayInFile(Copyable, Movable):
    """An array that is left in the file, as images are."""

    var offset: Int  # the byte that it starts at
    var size: Int  # how many values it has
    var value_bytes: Int


comptime Value = Variant[Int, Float64, String, ArrayInFile]


struct Tags(Copyable, Movable, Sized):
    """All tags of a file, by their names and those of the groups they are in.

    The names are joined with dots, e.g. `ImageList.1.Name`; tags without a name
    have their position in the group, from 0.
    """

    var values: Dict[String, Value]

    def __init__(out self):
        self.values = Dict[String, Value]()

    def __len__(self) -> Int:
        return len(self.values)

    def __contains__(self, name: String) -> Bool:
        return name in self.values

    def int(self, name: String) raises -> Int:
        return self._get[Int](name, "an integer")

    def float(self, name: String) raises -> Float64:
        """A number, whether it is stored as an integer or not."""
        var value = self._find(name)
        if value.isa[Int]():
            return Float64(value[Int])
        return self._get[Float64](name, "a number")

    def string(self, name: String) raises -> String:
        return self._get[String](name, "text")

    def array(self, name: String) raises -> ArrayInFile:
        return self._get[ArrayInFile](name, "an array")

    def _find(self, name: String) raises -> Value:
        if name not in self.values:
            raise Error("there is no tag ", name)
        return self.values[name].copy()

    def _get[T: Copyable](self, name: String, kind: String) raises -> T:
        var value = self._find(name)
        if not value.isa[T]():
            raise Error("the tag ", name, " is not ", kind)
        return value[T].copy()


struct TagReader(Movable):
    """Reads the tags of an open file, from the first byte on."""

    var fd: Int
    var file_size: Int
    var at: Int
    var version: Int
    var big_endian: Bool  # the data, not the tree
    var tags: Tags
    var _window: List[UInt8]  # of the file, from `_start` on
    var _start: Int

    comptime WINDOW = 64 * 1024

    def __init__(out self, fd: Int, file_size: Int):
        self.fd = fd
        self.file_size = file_size
        self.at = 0
        self.version = 0
        self.big_endian = False
        self.tags = Tags()
        self._window = List[UInt8]()
        self._start = 0

    def read(mut self) raises:
        """Read all tags into `tags`."""
        self.version = self._uint(4)
        if self.version != 3 and self.version != 4:
            raise Error("not a DM3 or DM4 file")
        _ = self._size()  # of the file
        var little_endian = self._uint(4)
        if little_endian > 1:
            raise Error("not a DM3 or DM4 file")
        self.big_endian = little_endian == 0
        self._group("", 0)

    # -----------------------------------------------------------------------

    def _skip(mut self, count: Int) raises -> Int:
        """Pass over some bytes, that must be there, and say where they start.
        """
        var start = self.at
        if count < 0 or count > self.file_size - start:
            raise Error("the file ends before its data does")
        self.at += count
        return start

    def _bytes(mut self, count: Int) raises -> Int:
        """Pass over some bytes, and say where they are in `_window`."""
        var start = self._skip(count)
        if start < self._start or self.at > self._start + len(self._window):
            var size = min(max(count, Self.WINDOW), self.file_size - start)
            self._window = List[UInt8](unsafe_uninit_length=size)
            self._start = start
            var into = BytePtr(
                unsafe_from_address=Int(self._window.unsafe_ptr())
            )
            if not read_bytes(self.fd, start, size, into):
                raise Error("the file can't be read")
        return start - self._start

    def _uint(mut self, width: Int, big_endian: Bool = True) raises -> Int:
        return Int(self._bits(width, big_endian))

    def _bits(mut self, width: Int, big_endian: Bool) raises -> UInt64:
        var at = self._bytes(width)
        var bits = UInt64(0)
        for i in range(width):
            var byte = self._window[at + (i if big_endian else width - 1 - i)]
            bits = bits << 8 | UInt64(byte)
        return bits

    def _size(mut self) raises -> Int:
        return self._uint(8 if self.version == 4 else 4)

    def _group(mut self, path: String, depth: Int) raises:
        if depth > DEEPEST:
            raise Error("damaged: its groups of tags don't end")
        _ = self._skip(2)  # sorted? open?
        for i in range(self._size()):
            var kind = self._uint(1)
            var name = self._latin1(self._uint(2))
            var full = path + (name if name else String(i))
            if self.version == 4:
                _ = self._size()  # of the tag
            if kind == GROUP:
                self._group(full + ".", depth + 1)
            elif kind == DATA:
                self._data(full, name)
            else:
                raise Error("damaged: there is no tag type ", kind)

    def _latin1(mut self, count: Int) raises -> String:
        var at = self._bytes(count)
        var text = String()
        for i in range(at, at + count):
            text += chr(Int(self._window[i]))
        return text^

    def _utf16(mut self, units: Int, big_endian: Bool) raises -> String:
        var text = String()
        var high = 0  # the first half of a character that takes two units
        for _ in range(units):
            var unit = self._uint(2, big_endian)
            if 0xD800 <= unit < 0xDC00:
                high = unit
            elif 0xDC00 <= unit < 0xE000:
                if high != 0:
                    text += chr(
                        0x10000 + ((high - 0xD800) << 10) + (unit - 0xDC00)
                    )
                high = 0
            elif unit != 0:
                text += chr(unit)
        return text^

    def _data(mut self, path: String, name: String) raises:
        """The data of a tag, after a description of its type."""
        if self._uint(4) != 0x25252525:  # %%%%
            raise Error("damaged: a tag's data does not start where it should")
        var count = self._size()
        if not 0 < count <= LONGEST_DESCRIPTION:
            raise Error("damaged: a tag's type has ", count, " parts")
        var description = List[Int](capacity=count)
        for _ in range(count):
            description.append(self._size())
        if description[0] == STRING and count == 2:
            self.tags.values[path] = Value(
                self._utf16(description[1] // 2, False)
            )
        elif description[0] == ARRAY and count >= 3:
            var size = description[count - 1]
            var width = 0
            for kind in _kinds(description, 1, count - 1):
                width += _width(kind)
            if size < 0 or size > self.file_size // width:
                raise Error("the file ends before its data does")
            var is_text = (
                description[1] == UINT16
                and name != "Data"
                and size * width <= LARGE
            )
            if is_text:  # how DigitalMicrograph keeps it
                self.tags.values[path] = Value(
                    self._utf16(size, self.big_endian)
                )
            else:
                var start = self._skip(size * width)
                self.tags.values[path] = Value(ArrayInFile(start, size, width))
        elif description[0] == STRUCT:
            var i = 0
            for kind in _kinds(description, 0, count):
                self.tags.values[String(path, ".", i)] = self._value(kind)
                i += 1
        elif count == 1:
            self.tags.values[path] = self._value(description[0])
        else:
            raise Error("damaged: a tag has no known type")

    def _value(mut self, kind: Int) raises -> Value:
        var width = _width(kind)
        var bits = self._bits(width, self.big_endian)
        if kind == 6:
            return Value(Float64(bitcast[DType.float32](UInt32(bits))))
        elif kind == 7:
            return Value(bitcast[DType.float64](bits))
        elif kind in (2, 3, 9, 11):  # signed: repeat the first bit
            var unused = UInt64(64 - 8 * width)
            return Value(
                Int(bitcast[DType.int64](bits << unused) >> Int64(unused))
            )
        return Value(Int(bits))


def _width(kind: Int) raises -> Int:
    """The bytes of a value of a type."""
    if kind in (8, 9, 10):  # bool, int8, uint8
        return 1
    elif kind in (2, 4):  # int16, uint16
        return 2
    elif kind in (3, 5, 6):  # int32, uint32, float32
        return 4
    elif kind in (7, 11, 12):  # float64, int64, uint64
        return 8
    raise Error("damaged: there is no data type ", kind)


def _kinds(description: List[Int], start: Int, stop: Int) raises -> List[Int]:
    """The types of the fields of a struct, or the type of a single value."""
    if description[start] != STRUCT:
        if stop - start != 1:
            raise Error("damaged: a tag has no known type")
        return [description[start]]
    # the length of its name, how many fields, then two numbers for each: the
    # length of the field's name, and its type
    var kinds = List[Int]()
    for i in range(start + 4, stop, 2):
        kinds.append(description[i])
    if stop - start < 5 or len(kinds) != description[start + 2]:
        raise Error("damaged: a struct is not described in full")
    return kinds^
