"""`Atoms`: the atoms of a structure, as columns."""

from .elements import Element, find_element
from .names import Names


struct Atoms(Copyable, Movable, Sized):
    """The atoms of a structure, with a column for each of their properties.

        var atoms = read("model.cif")
        print(len(atoms), atoms.chain[0], atoms.residue[0], atoms.x[0])

    All columns have a row for each atom. Atoms are of one residue if they have
    the same model, chain, `residue_id`, `insertion_code` and `residue`.
    """

    var model: List[Int64]
    var chain: Names
    var residue: Names
    """The name of the residue, such as ALA."""
    var residue_id: List[Int64]
    var insertion_code: Names
    """The letter after a residue's number, as in 52A. Mostly empty."""
    var atom: Names
    var alternate: Names
    """Which of several alternative places of the atom this is. Mostly empty."""
    var element: Names
    """The symbol, such as Fe; X if it isn't known."""
    var is_heteroatom: List[Bool]
    """Whether the atom is of water, a ligand or a modified residue."""
    var x: List[Float64]
    """In Angstroms, as y and z."""
    var y: List[Float64]
    var z: List[Float64]
    var charge: List[Int64]
    var occupancy: List[Float64]
    var b_isotropic: List[Float64]

    def __init__(out self):
        """No atoms: `append` them."""
        self = Self(unsafe_uninit_length=0)

    def __init__(out self, *, unsafe_uninit_length: Int):
        """Atoms whose numbers are yet to be written, and without names."""
        var n = unsafe_uninit_length
        self.model = List[Int64](unsafe_uninit_length=n)
        self.chain = Names()
        self.residue = Names()
        self.residue_id = List[Int64](unsafe_uninit_length=n)
        self.insertion_code = Names()
        self.atom = Names()
        self.alternate = Names()
        self.element = Names()
        self.is_heteroatom = List[Bool](unsafe_uninit_length=n)
        self.x = List[Float64](unsafe_uninit_length=n)
        self.y = List[Float64](unsafe_uninit_length=n)
        self.z = List[Float64](unsafe_uninit_length=n)
        self.charge = List[Int64](unsafe_uninit_length=n)
        self.occupancy = List[Float64](unsafe_uninit_length=n)
        self.b_isotropic = List[Float64](unsafe_uninit_length=n)

    def __len__(self) -> Int:
        return len(self.x)

    def append(
        mut self,
        *,
        chain: String,
        residue: String,
        residue_id: Int,
        atom: String,
        element: String,
        x: Float64,
        y: Float64,
        z: Float64,
        model: Int = 1,
        insertion_code: String = "",
        alternate: String = "",
        is_heteroatom: Bool = False,
        charge: Int = 0,
        occupancy: Float64 = 1,
        b_isotropic: Float64 = 0,
    ):
        """Add an atom."""
        self.model.append(Int64(model))
        self.chain.append(chain)
        self.residue.append(residue)
        self.residue_id.append(Int64(residue_id))
        self.insertion_code.append(insertion_code)
        self.atom.append(atom)
        self.alternate.append(alternate)
        self.element.append(element)
        self.is_heteroatom.append(is_heteroatom)
        self.x.append(x)
        self.y.append(y)
        self.z.append(z)
        self.charge.append(Int64(charge))
        self.occupancy.append(occupancy)
        self.b_isotropic.append(b_isotropic)

    def take(self, rows: List[Int]) -> Self:
        """Some of the atoms, by their rows, in the order of `rows`."""
        var atoms = Self()
        atoms.model = taken(self.model, rows)
        atoms.chain = taken(self.chain, rows)
        atoms.residue = taken(self.residue, rows)
        atoms.residue_id = taken(self.residue_id, rows)
        atoms.insertion_code = taken(self.insertion_code, rows)
        atoms.atom = taken(self.atom, rows)
        atoms.alternate = taken(self.alternate, rows)
        atoms.element = taken(self.element, rows)
        atoms.is_heteroatom = taken(self.is_heteroatom, rows)
        atoms.x = taken(self.x, rows)
        atoms.y = taken(self.y, rows)
        atoms.z = taken(self.z, rows)
        atoms.charge = taken(self.charge, rows)
        atoms.occupancy = taken(self.occupancy, rows)
        atoms.b_isotropic = taken(self.b_isotropic, rows)
        return atoms^

    def elements(self) -> List[Element]:
        """The element of each atom, with its number, weight and radii."""
        var known = [find_element(name) for name in self.element.unique]
        return [known[Int(code)].copy() for code in self.element.codes]

    def check(self) raises:
        """Raise an error if the columns aren't of one length."""
        var n = len(self)
        if (
            len(self.model) != n
            or len(self.chain) != n
            or len(self.residue) != n
            or len(self.residue_id) != n
            or len(self.insertion_code) != n
            or len(self.atom) != n
            or len(self.alternate) != n
            or len(self.element) != n
            or len(self.is_heteroatom) != n
            or len(self.y) != n
            or len(self.z) != n
            or len(self.charge) != n
            or len(self.occupancy) != n
            or len(self.b_isotropic) != n
        ):
            raise Error("the columns of the atoms have different lengths")


def taken[T: Copyable](values: List[T], rows: List[Int]) -> List[T]:
    return [values[row].copy() for row in rows]


def taken(names: Names, rows: List[Int]) -> Names:
    var some = Names()
    some.unique = names.unique.copy()
    some.codes = [names.codes[row] for row in rows]
    return some^
