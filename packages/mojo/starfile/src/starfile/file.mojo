"""`StarFile`: the data blocks of a STAR file, read from it or to write to one."""

from .blocks import DataBlock
from .reader import Reader
from .writer import write_block


struct StarFile(Copyable, Movable, Sized):
    """The data blocks of a STAR file, in their order.

        var star = StarFile("particles.star")
        var x = star["particles"].floats("rlnCoordinateX")
        var voltage = star["optics"].float("rlnVoltage")

    The columns are integers if all their values are, else floats if all are
    numbers or missing (`nan`, `<NA>`, `""`), else text.
    """

    var blocks: List[DataBlock]

    def __init__(out self):
        """No blocks: `add` them."""
        self.blocks = List[DataBlock]()

    def __init__(
        out self,
        path: String,
        *,
        as_strings: List[String] = List[String](),
        threads: Optional[Int] = None,
    ) raises:
        """Read a file.

        Args:
            path: The file.
            as_strings: Names of columns to read as text whatever they hold.
            threads: At most this many; by default, one per physical core.
        """
        var text: List[UInt8]
        with open(path, "r") as file:
            text = file.read_bytes()
        try:
            var reader = Reader(text^, as_strings, threads)
            self.blocks = reader.read()
        except error:
            raise Error(path, ": ", error)
        if len(self.blocks) == 0:
            raise Error(path, " has no data blocks: is it a STAR file?")

    @staticmethod
    def parse(
        text: String,
        *,
        as_strings: List[String] = List[String](),
        threads: Optional[Int] = None,
    ) raises -> Self:
        """The blocks of a file's text."""
        var star = Self()
        var reader = Reader(List[UInt8](text.as_bytes()), as_strings, threads)
        star.blocks = reader.read()
        return star^

    def __len__(self) -> Int:
        return len(self.blocks)

    def __contains__(self, block: String) -> Bool:
        return Bool(self._find(block))

    def block_names(self) -> List[String]:
        return [block.name for block in self.blocks]

    def __getitem__(
        ref self, block: String
    ) raises -> ref[self.blocks[0]] DataBlock:
        """The block of a name, without `data_`."""
        var index = self._find(block)
        if not index:
            raise Error("there is no block data_", block)
        return self.blocks[index.value()]

    def add(mut self, var block: DataBlock):
        """Add a block, or replace the one of that name."""
        var at = self._find(block.name)
        if at:
            self.blocks[at.value()] = block^
        else:
            self.blocks.append(block^)

    def to_string(self) raises -> String:
        """The text of the file."""
        var text = String()
        for block in self.blocks:
            write_block(block, text)
        return text^

    def write(self, path: String) raises:
        """Write the blocks to a file, replacing it.

        Numbers are written in full: reading the file gives the same values.
        """
        var text = self.to_string()  # before the file is opened, and emptied
        with open(path, "w") as file:
            file.write(text)

    def _find(self, block: String) -> Optional[Int]:
        # the last, if several have the name
        for i in reversed(range(len(self.blocks))):
            if self.blocks[i].name == block:
                return i
        return None
