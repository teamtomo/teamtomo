# mmdf

Read and write macromolecular structures, in mmCIF and PDB files, in Mojo: the atoms as
columns, and crystal structures as their biological assembly, on several threads. No
Python is involved. The conda package holds Mojo source, for Mojo 1.3.

## Install

With [pixi](https://pixi.sh), from the mojo-forge channel:

```toml
[workspace]
channels = ["https://prefix.dev/mojo-forge", "https://conda.modular.com/max", "conda-forge"]

[dependencies]
mmdf = "*"
```

## Use

```mojo
from mmdf import read, write


def main() raises:
    var atoms = read("4v6x.cif")
    print(len(atoms), "atoms in", len(atoms.chain.unique), "chains")
    print(atoms.chain[0], atoms.residue[0], atoms.residue_id[0], atoms.x[0])

    var calpha = atoms.atom.code("CA")
    var trace = atoms.take(
        [i for i in range(len(atoms)) if Int(atoms.atom.codes[i]) == calpha]
    )
    write("trace.pdb", trace)
```

| | |
| --- | --- |
| `read(path)` | the atoms of the first biological assembly of a file |
| `read(path, assembly=False)` | the atoms as they were deposited |
| `write(path, atoms)` | write `.cif`, `.mmcif`, `.pdb` or `.ent` |
| `atoms.x`, `.y`, `.z`, `.occupancy`, `.b_isotropic` | `List[Float64]` |
| `atoms.model`, `.residue_id`, `.charge` | `List[Int64]` |
| `atoms.is_heteroatom` | `List[Bool]` |
| `atoms.chain`, `.residue`, `.atom`, `.element`, `.insertion_code`, `.alternate` | `Names`, columns of text |
| `atoms.take(rows)`, `atoms.append(chain="A", ...)` | some of the atoms, or one more |
| `atoms.elements()` | the atomic number, weight and radii of each atom |

`Names` has each different string once, in `unique`, and for each atom which of them it
is, in `codes`. `names[i]` is the string of an atom, and `names.code("CA")` the code of a
string.

To run the example: `mojo run examples/center_of_mass.mojo model.cif`.

## Conventions

- **Names and numbers** are the author's (`auth_asym_id`, `auth_seq_id`, ...), and the
  others where a file lacks those.
- **Insertion codes**: residue 52A has the `residue_id` 52 and the `insertion_code` A.
- **Assemblies.** Chains keep their names unless one is there more than once: then they
  are numbered (A1, A2, ...). Images of an atom that are within 0.2 Å of each other, on
  an axis of symmetry, are merged, and their occupancies summed (up to 1).
- **Order.** Atoms of one chain are together, also if the file has its water elsewhere.
- **Writing** gives positions three decimals. A PDB file can't hold long names, such as
  those of chains in a large assembly: `write` then asks for a `.cif` file.
- It reads the atoms and the assemblies, and nothing else of a file. Files that are
  compressed have to be unpacked first.

It reads structures as [gemmi](https://gemmi.readthedocs.io) does, which the tests
compare it with. Of these, gemmi 0.7.4 does otherwise:

- products of operators, such as `(1-60)(61-88)` in the capsid 1m4x, are all there: gemmi
  applies the first 60 of these 1680;
- values that aren't numbers where there should be one are errors, rather than 0.

## Speed

Milliseconds for files in memory, on a 48-core Linux machine that was in use, with the
first biological assembly:

| | atoms | gemmi 0.7.4 | mmdf |
| --- | ---: | ---: | ---: |
| 4v6x, a ribosome | 237,685 | 1245 | 45 |
| 7k00, a ribosome | 149,338 | 512 | 36 |
| 1dat, ferritin: 24 copies of a chain | 36,112 | 37 | 4 |
| 1ehz, a tRNA | 1,821 | 9 | 2 |

gemmi reads all of a file, and not only the atoms, on one thread.

## Develop

From the root of the TeamTomo repository:

```bash
cd packages/mojo/mmdf
mojo run -I src tests/test_structures.mojo
rattler-build build --recipe conda.recipe -c https://conda.modular.com/max -c conda-forge
```

The Python package
[mmdf](https://github.com/teamtomo/teamtomo/tree/main/packages/io/mmdf) gives the same
atoms as a pandas dataframe, and reads files with gemmi rather than with this package. Its
tests compare this package with gemmi, and run the tests here.

## Credits

Written by the TeamTomo contributors, after the Python mmdf by Alister Burt.

- [gemmi](https://github.com/project-gemmi/gemmi), by Marcin Wojdyr and others, defines
  what is read. The code here is not from it; the values of the elements are its.
- The formats: [mmCIF](https://mmcif.wwpdb.org) and
  [PDB](https://www.wwpdb.org/documentation/file-format).

BSD 3-Clause, see [LICENSE](LICENSE).
