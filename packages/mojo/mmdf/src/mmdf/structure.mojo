"""Reading and writing the files of structures."""

from std.sys import num_physical_cores

from .assembly import assemble
from .atoms import Atoms
from .cif import read_cif
from .files import PADDING, read_file
from .names import BytePtr
from .parts import put_in_order
from .pdb import read_pdb
from .tokens import starts_with
from .writer import to_cif, to_pdb


def read(
    path: String, *, assembly: Bool = True, threads: Optional[Int] = None
) raises -> Atoms:
    """Read the atoms of an mmCIF or a PDB file.

    Args:
        path: The file. What it is depends on what it holds, not on its name.
        assembly: Build the first biological assembly that the file describes, so
            that a crystal structure gives the whole particle, rather than its
            asymmetric unit. Chains keep their names unless one is there more than
            once: then they are numbered (A1, A2, ...). Images of an atom that
            coincide on an axis of symmetry are merged, and their occupancies
            summed (up to 1). If False, or if the file describes none, the atoms
            are as they were deposited.
        threads: At most this many; by default, one per physical core.
    """
    if threads and threads.value() < 1:
        raise Error("threads must be at least 1, not ", threads.value())
    var n_threads = threads.or_else(num_physical_cores())
    var bytes = read_file(path)
    var size = len(bytes) - PADDING
    var text = BytePtr(unsafe_from_address=Int(bytes.unsafe_ptr()))
    try:
        if size >= 2 and bytes[0] == 0x1F and bytes[1] == 0x8B:
            raise Error("it is compressed with gzip: unpack it first")
        var found = read_cif(text, size, n_threads) if _is_cif(
            text, size
        ) else read_pdb(text, size, n_threads)
        _ = bytes^  # read by address until here
        put_in_order(found[0])
        if assembly and len(found[1]) > 0:
            return assemble(found[0], found[1], n_threads)
        return found[0].atoms.copy()
    except error:
        raise Error(path, ": ", error)


def _is_cif(text: BytePtr, size: Int) -> Bool:
    """Whether the text starts with a data block, after blanks and comments."""
    from .tokens import next_token

    var at = 0
    var token = next_token(text, at, size)
    return starts_with(text, token.start, size, "data_")


def write(path: String, atoms: Atoms, *, threads: Optional[Int] = None) raises:
    """Write atoms to a file, replacing it.

    Args:
        path: The file: mmCIF if its name ends in .cif or .mmcif, and PDB if it ends
            in .pdb or .ent. Positions have three decimals in both. A PDB file
            can't hold long names, such as those of chains of a large assembly.
        atoms: The atoms, which are written in their order.
        threads: At most this many; by default, one per physical core.
    """
    var n_threads = threads.or_else(num_physical_cores())
    var name = path.lower()
    var text: String  # before the file is opened, and emptied
    if name.endswith(".cif") or name.endswith(".mmcif"):
        text = to_cif(atoms, n_threads)
    elif name.endswith(".pdb") or name.endswith(".ent"):
        text = to_pdb(atoms, n_threads)
    else:
        raise Error(
            "can't tell the format of ",
            path,
            " from its name: use .cif, .mmcif, .pdb or .ent",
        )
    with open(path, "w") as file:
        file.write(text)
