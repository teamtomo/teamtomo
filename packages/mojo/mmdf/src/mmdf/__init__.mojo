"""Macromolecular structures, in mmCIF and PDB files, as columns.

- `read`: the atoms of a file, as its first biological assembly;
- `write`: atoms to a file;
- `Atoms`: a column for each property of the atoms;
- `Names`: a column of text;
- `Element`: the atomic number, weight and radii of an element.
"""

from .atoms import Atoms
from .elements import Element, find_element
from .names import Names
from .structure import read, write
