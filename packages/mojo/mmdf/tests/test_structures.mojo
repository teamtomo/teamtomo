"""Structures as Mojo code reads, changes and writes them."""

from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mmdf import Atoms, Names, find_element, read, write


def _peptide() -> Atoms:
    var atoms = Atoms()
    for i in range(3):
        for atom in ["N", "CA"]:
            atoms.append(
                chain="A" if i < 2 else "B",
                residue="GLY" if i == 1 else "ALA",
                residue_id=52 if i < 2 else -1,
                insertion_code="A" if i == 1 else "",
                atom=atom,
                element=String(atom[byte=0:1]),
                x=Float64(i) + 0.125,
                y=-1,
                z=1000.5,
                charge=1 if atom == "N" else 0,
                occupancy=0.5,
                b_isotropic=20.25,
            )
    atoms.append(
        chain="B",
        residue="HEM",
        residue_id=1,
        atom="FE",
        element="Fe",
        x=0,
        y=0,
        z=0,
        is_heteroatom=True,
    )
    return atoms^


def _assert_same(a: Atoms, b: Atoms) raises:
    assert_equal(a.chain.strings(), b.chain.strings())
    assert_equal(a.residue.strings(), b.residue.strings())
    assert_equal(a.residue_id, b.residue_id)
    assert_equal(a.insertion_code.strings(), b.insertion_code.strings())
    assert_equal(a.atom.strings(), b.atom.strings())
    assert_equal(a.element.strings(), b.element.strings())
    assert_equal(a.is_heteroatom, b.is_heteroatom)
    assert_equal(a.x, b.x)
    assert_equal(a.y, b.y)
    assert_equal(a.z, b.z)
    assert_equal(a.charge, b.charge)
    assert_equal(a.occupancy, b.occupancy)
    assert_equal(a.b_isotropic, b.b_isotropic)


def test_written_atoms_are_read() raises:
    var atoms = _peptide()
    with TemporaryDirectory() as directory:
        for name in ["atoms.cif", "atoms.pdb"]:
            var path = join(directory, name)
            write(path, atoms)
            _assert_same(read(path), atoms)
            _assert_same(read(path, threads=1), atoms)


def test_some_of_the_atoms() raises:
    var atoms = _peptide()
    var calpha = atoms.atom.code("CA")
    var some = atoms.take(
        [i for i in range(len(atoms)) if Int(atoms.atom.codes[i]) == calpha]
    )
    assert_equal(len(some), 3)
    assert_equal(some.x, [0.125, 1.125, 2.125])
    assert_equal(some.residue.strings(), ["ALA", "GLY", "ALA"])
    assert_equal(some.residue[1], "GLY")


def test_elements() raises:
    var iron = find_element("FE")
    assert_equal(iron.symbol, "Fe")
    assert_equal(iron.atomic_number, 26)
    assert_almost_equal(iron.weight, 55.845, atol=0.01)
    assert_equal(find_element("Qq").symbol, "X")
    assert_equal(find_element("").atomic_number, 0)
    var numbers = [element.atomic_number for element in _peptide().elements()]
    assert_equal(numbers, [7, 6, 7, 6, 7, 6, 26])


def test_names() raises:
    var names = Names(["A", "B", "A", ""])
    assert_equal(len(names), 4)
    assert_equal(names.unique, ["A", "B", ""])
    names.append("B")
    assert_equal(names.strings(), ["A", "B", "A", "", "B"])
    assert_equal(names.code("C"), -1)
    var many = Names([String(i % 1000) for i in range(5000)])
    assert_equal(len(many.unique), 1000)
    assert_equal(many[4321], "321")


def test_what_is_refused() raises:
    var atoms = _peptide()
    with TemporaryDirectory() as directory:
        with assert_raises(contains="use .cif"):
            write(join(directory, "atoms.txt"), atoms)
        with assert_raises():
            _ = read(join(directory, "nothing.cif"))
        with assert_raises(contains="threads"):
            _ = read(join(directory, "nothing.cif"), threads=0)
        var long = atoms.copy()
        long.chain = Names([String("A10") for _ in range(len(atoms))])
        with assert_raises(contains="write to a .cif file"):
            write(join(directory, "atoms.pdb"), long)
        var far = atoms.copy()
        far.x[0] = 123456
        with assert_raises(contains="write to a .cif file"):
            write(join(directory, "atoms.pdb"), far)
        far.x[0] = Float64(0) / Float64(0)
        with assert_raises(contains="isn't finite"):
            write(join(directory, "atoms.cif"), far)
        _ = atoms.x.pop()
        with assert_raises(contains="different lengths"):
            write(join(directory, "atoms.cif"), atoms)
        assert_true(True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
