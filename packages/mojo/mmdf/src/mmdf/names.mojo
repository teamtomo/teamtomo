"""`Names`: a column of text in which the same strings come back again and again."""

comptime BytePtr = Pointer[UInt8, UntrackedOrigin[mut=True]]


struct Names(Copyable, Movable, Sized):
    """A column of text, such as the names of atoms' residues.

    Each different string is there once, in `unique`, and `codes` says which of
    them each row has: comparing and copying rows is as fast as for numbers.
    """

    var unique: List[String]
    var codes: List[Int32]

    def __init__(out self):
        self.unique = List[String]()
        self.codes = List[Int32]()

    def __init__(out self, values: List[String]):
        self = Self()
        var coder = Coder()
        for value in values:
            self.codes.append(coder.code(value))
        self.unique = coder.unique.copy()

    def __len__(self) -> Int:
        return len(self.codes)

    def __getitem__(ref self, row: Int) -> ref[self.unique[0]] String:
        return self.unique[Int(self.codes[row])]

    def code(self, value: String) -> Int:
        """The code of a string, or -1 if no row can have it."""
        for i in range(len(self.unique)):
            if self.unique[i] == value:
                return i
        return -1

    def append(mut self, value: String):
        """Add a row."""
        var code = self.code(value)
        if code < 0:
            code = len(self.unique)
            self.unique.append(value)
        self.codes.append(Int32(code))

    def strings(self) -> List[String]:
        """The string of each row."""
        return [self.unique[Int(code)] for code in self.codes]


struct Coder(Copyable, Movable):
    """Gives each different string a number, in the order that they come."""

    var unique: List[String]
    var _slots: List[Int32]  # of a hash table: a code, or -1
    var _last: Int  # the code given last, which often is the next one too

    def __init__(out self):
        self.unique = List[String]()
        self._slots = List[Int32](length=64, fill=-1)
        self._last = -1

    def code(mut self, value: String) -> Int32:
        var copy = value
        var bytes = copy.as_bytes()
        var code = self.code(
            BytePtr(unsafe_from_address=Int(bytes.unsafe_ptr())), len(bytes)
        )
        _ = copy^  # used by address until here
        return code

    @always_inline
    def code(mut self, text: BytePtr, size: Int) -> Int32:
        """The number of the string of `size` bytes."""
        if self._last >= 0 and self._is(self._last, text, size):
            return Int32(self._last)
        return self._find(text, size)

    def _find(mut self, text: BytePtr, size: Int) -> Int32:
        var slot = self._hash(text, size)
        while self._slots[slot] >= 0:
            var code = Int(self._slots[slot])
            if self._is(code, text, size):
                self._last = code
                return Int32(code)
            slot = (slot + 1) & (len(self._slots) - 1)
        var code = len(self.unique)
        self.unique.append(
            String(
                from_utf8_lossy=Span[UInt8, MutUntrackedOrigin](
                    unsafe_ptr=text, length=size
                )
            )
        )
        self._slots[slot] = Int32(code)
        self._last = code
        if 2 * len(self.unique) > len(self._slots):
            self._grow()
        return Int32(code)

    @always_inline
    def _is(self, code: Int, text: BytePtr, size: Int) -> Bool:
        var bytes = self.unique[code].as_bytes()
        if len(bytes) != size:
            return False
        for i in range(size):
            if bytes[i] != text[unsafe_offset=i]:
                return False
        return True

    def _hash(self, text: BytePtr, size: Int) -> Int:
        var hash: UInt64 = 14695981039346656037
        for i in range(size):
            hash = (hash ^ UInt64(text[unsafe_offset=i])) * 1099511628211
        return Int((hash ^ (hash >> 29)) & UInt64(len(self._slots) - 1))

    def _grow(mut self):
        self._slots = List[Int32](length=4 * len(self._slots), fill=-1)
        for code in range(len(self.unique)):
            var bytes = self.unique[code].as_bytes()
            var slot = self._hash(
                BytePtr(unsafe_from_address=Int(bytes.unsafe_ptr())), len(bytes)
            )
            while self._slots[slot] >= 0:
                slot = (slot + 1) & (len(self._slots) - 1)
            self._slots[slot] = Int32(code)
