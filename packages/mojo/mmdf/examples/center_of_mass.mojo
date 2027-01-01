"""Write the alpha carbons of a structure, and print its center of mass.

    mojo run center_of_mass.mojo model.cif
"""

from std.os.path import join
from std.sys import argv
from std.tempfile import TemporaryDirectory

from mmdf import Atoms, read, write


def helix() -> Atoms:
    """A few residues, for when there is no file."""
    var atoms = Atoms()
    var xs: List[Float64] = [2.3, -0.4, -2.2]
    var ys: List[Float64] = [0, 2.3, -0.8]
    for i in range(9):
        for atom in ["CA", "C"]:
            atoms.append(
                chain="A",
                residue="ALA",
                residue_id=i + 1,
                atom=atom,
                element="C",
                x=xs[i % 3],
                y=ys[i % 3],
                z=1.5 * Float64(i),
            )
    return atoms^


def main() raises:
    with TemporaryDirectory() as directory:
        var path = join(directory, "helix.cif")
        write(path, helix())
        if len(argv()) > 1:
            path = String(argv()[1])

        var atoms = read(path)
        var elements = atoms.elements()
        var mass: Float64 = 0
        var x: Float64 = 0
        var y: Float64 = 0
        var z: Float64 = 0
        for i in range(len(atoms)):
            var weight = elements[i].weight * atoms.occupancy[i]
            mass += weight
            x += weight * atoms.x[i]
            y += weight * atoms.y[i]
            z += weight * atoms.z[i]
        print(len(atoms), "atoms in", len(atoms.chain.unique), "chains")
        print("center of mass:", x / mass, y / mass, z / mass)

        var calpha = atoms.atom.code("CA")
        var trace = atoms.take(
            [i for i in range(len(atoms)) if Int(atoms.atom.codes[i]) == calpha]
        )
        write(join(directory, "trace.pdb"), trace)
        print("wrote", len(trace), "alpha carbons")
