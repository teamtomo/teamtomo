# torch-structure-manipulation

[![License](https://img.shields.io/pypi/l/torch-structure-manipulation.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/primitives/torch-structure-manipulation/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-structure-manipulation.svg?color=green)](https://pypi.org/project/torch-structure-manipulation)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-structure-manipulation.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Typed, in-memory utilities for atomic structures:

- `AtomicStructure.from_dataframe` converts mmdf-compatible DataFrames into
  device-aware tensors, with positions stored in `(z, y, x)` array order.
- `AtomicStructure.from_annotated_dataframe` annotates bonding metadata and
  then constructs the structure in one step.
- `AtomicStructure.from_atomic_numbers` builds a structure from coordinate and
  atomic-number tensors when there is no DataFrame. It replaces
  `AtomStack`, which `torch-calculate-electrostatic-potential` no longer provides.
- `annotate_bonding_environments` adds template-derived bonding and
  `protein`/`rna`/`other` molecule annotations without reading files.
- `classify_structure_composition` and `get_scattering_provider_keys` expose
  aggregate composition labels and per-atom Peng provider keys respectively.
- Centering, rotation, translation, atom selection, and coordinate conversion
  helpers are re-exported from the package root (also available under
  ``structure_transforms``).

```python
import mmdf

from torch_structure_manipulation import (
    AtomicStructure,
    annotate_bonding_environments,
    center_structure,
)

# File I/O belongs to the caller; mmdf is not a runtime dependency.
atoms = mmdf.read("structure.cif")
structure = AtomicStructure.from_annotated_dataframe(atoms, include_hydrogens=False)

# Or annotate first when you still need the DataFrame:
annotated = annotate_bonding_environments(atoms)
centered = center_structure(annotated, center_point=(0.0, 0.0, 0.0), zyx=False)
structure = AtomicStructure.from_dataframe(centered)
```

## Changed in 0.7.0

- `apply_rotation()` and `apply_rotation_to_coords()` take the rotation matrix
  in the same order as the coordinates: zyx with `zyx=True` (the default), xyz
  with `zyx=False`. With zyx coordinates the matrix used to be xyz. Nothing
  raises: flip xyz matrices with `torch.flip(R, dims=(-2, -1))`.

## License

This project is licensed under the BSD 3-Clause License; see `LICENSE`.
