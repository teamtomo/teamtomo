"""The contents of a STAR file: data blocks, made of named, typed columns."""

from std.utils import Variant


struct Column(Copyable, Movable, Sized):
    """A named column: all integers, all floating-point numbers, or all text.

    `values` can be read and changed in place, as in
    `column.values[List[Float64]][0]`. Missing numbers are NaN, so a column of
    integers with missing values is one of floats.
    """

    comptime Values = Variant[List[Int64], List[Float64], List[String]]

    var name: String
    var values: Self.Values

    def __init__(out self, name: String, var values: List[Int64]):
        self.name = name
        self.values = values^

    def __init__(out self, name: String, var values: List[Float64]):
        self.name = name
        self.values = values^

    def __init__(out self, name: String, var values: List[String]):
        self.name = name
        self.values = values^

    def is_int(self) -> Bool:
        return self.values.isa[List[Int64]]()

    def is_float(self) -> Bool:
        return self.values.isa[List[Float64]]()

    def is_string(self) -> Bool:
        return self.values.isa[List[String]]()

    def __len__(self) -> Int:
        if self.is_int():
            return len(self.values[List[Int64]])
        if self.is_float():
            return len(self.values[List[Float64]])
        return len(self.values[List[String]])

    def kind(self) -> String:
        """`"int"`, `"float"` or `"string"`."""
        if self.is_int():
            return "int"
        return "float" if self.is_float() else "string"

    def ints(self) raises -> List[Int64]:
        """A copy of the values, which must be integers."""
        if self.is_int():
            return self.values[List[Int64]].copy()
        self._raise_unless_empty("integers")
        return List[Int64]()

    def floats(self) raises -> List[Float64]:
        """A copy of the values, which must be numbers, as floats."""
        if self.is_float():
            return self.values[List[Float64]].copy()
        if self.is_int():
            ref ints = self.values[List[Int64]]
            var floats = List[Float64](capacity=len(ints))
            for value in ints:
                floats.append(Float64(value))
            return floats^
        self._raise_unless_empty("numbers")
        return List[Float64]()

    def strings(self) raises -> List[String]:
        """A copy of the values, which must be text.

        Numbers don't have the text they were read from. `as_strings`, when
        reading, keeps it.
        """
        if self.is_string():
            return self.values[List[String]].copy()
        self._raise_unless_empty(
            "text (to read it as text, name it in as_strings)"
        )
        return List[String]()

    def _raise_unless_empty(self, wanted: String) raises:
        # a column without rows is of any type
        if len(self) > 0:
            raise Error(
                "column ",
                self.name,
                " holds ",
                self.kind(),
                " values, not ",
                wanted,
            )


struct DataBlock(Copyable, Movable):
    """A data block: a table (a loop), or a list of names, each with one value.

    Both have columns: those of a list of names have one row.
    """

    var name: String
    """What follows `data_`; it can be empty."""
    var is_loop: Bool
    var columns: List[Column]

    def __init__(out self, name: String, *, is_loop: Bool = True):
        """A block without columns: `add` them."""
        self.name = name
        self.is_loop = is_loop
        self.columns = List[Column]()

    def n_rows(self) -> Int:
        return len(self.columns[0]) if len(self.columns) > 0 else 0

    def __contains__(self, column: String) -> Bool:
        return Bool(self._find(column))

    def column_names(self) -> List[String]:
        return [column.name for column in self.columns]

    def __getitem__(
        ref self, column: String
    ) raises -> ref[self.columns[0]] Column:
        """The column of a name (the first, if several have it)."""
        var index = self._find(column)
        if not index:
            raise Error("block data_", self.name, " has no column ", column)
        return self.columns[index.value()]

    def _find(self, column: String) -> Optional[Int]:
        for i in range(len(self.columns)):
            if self.columns[i].name == column:
                return i
        return None

    # -----------------------------------------------------------------------
    # columns, and the value of a name
    # -----------------------------------------------------------------------

    def ints(self, column: String) raises -> List[Int64]:
        """A copy of a column of integers."""
        return self[column].ints()

    def floats(self, column: String) raises -> List[Float64]:
        """A copy of a column of numbers, as floats."""
        return self[column].floats()

    def strings(self, column: String) raises -> List[String]:
        """A copy of a column of text."""
        return self[column].strings()

    def int(self, column: String) raises -> Int64:
        """The only value of a column, which must be an integer."""
        self._check_one_row()
        return self.ints(column)[0]

    def float(self, column: String) raises -> Float64:
        """The only value of a column, which must be a number."""
        self._check_one_row()
        return self.floats(column)[0]

    def string(self, column: String) raises -> String:
        """The only value of a column, which must be text."""
        self._check_one_row()
        return self.strings(column)[0]

    def _check_one_row(self) raises:
        if self.n_rows() != 1:
            raise Error(
                "block data_",
                self.name,
                " has ",
                self.n_rows(),
                " rows, not one",
            )

    # -----------------------------------------------------------------------
    # changes
    # -----------------------------------------------------------------------

    def add_ints(mut self, column: String, var values: List[Int64]) raises:
        """Add a column, or replace the one of that name."""
        self.add(Column(column, values^))

    def add_floats(mut self, column: String, var values: List[Float64]) raises:
        """Add a column, or replace the one of that name."""
        self.add(Column(column, values^))

    def add_strings(mut self, column: String, var values: List[String]) raises:
        """Add a column, or replace the one of that name."""
        self.add(Column(column, values^))

    def add_int(mut self, column: String, value: Int64) raises:
        """Add a column of one value, or replace the one of that name."""
        self.add_ints(column, [value])

    def add_float(mut self, column: String, value: Float64) raises:
        """Add a column of one value, or replace the one of that name."""
        self.add_floats(column, [value])

    def add_string(mut self, column: String, value: String) raises:
        """Add a column of one value, or replace the one of that name."""
        self.add_strings(column, [value])

    def add(mut self, var column: Column) raises:
        """Add a column, or replace the one of that name."""
        var at = self._find(column.name)
        var is_only = len(self.columns) == 0 or (at and len(self.columns) == 1)
        if self.is_loop:
            if not is_only and len(column) != self.n_rows():
                raise Error(
                    "column ",
                    column.name,
                    " has ",
                    len(column),
                    " rows, and block data_",
                    self.name,
                    " has ",
                    self.n_rows(),
                )
        elif len(column) != 1:
            raise Error(
                "column ",
                column.name,
                " has ",
                len(column),
                " rows: block data_",
                self.name,
                " isn't a loop, and has one",
            )
        if at:
            self.columns[at.value()] = column^
        else:
            self.columns.append(column^)
