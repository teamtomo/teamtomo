"""Atoms as a table, from and to gemmi's structures."""

from collections.abc import Sequence
from typing import Any

import gemmi
import numpy as np
import pandas as pd

HEADINGS = [
    "model",
    "chain",
    "residue",
    "residue_id",
    "atom",
    "element",
    "atomic_number",
    "atomic_weight",
    "covalent_radius",
    "van_der_waals_radius",
    "heteroatom_flag",
    "x",
    "y",
    "z",
    "charge",
    "occupancy",
    "b_isotropic",
    "insertion_code",
]
#: Columns that `df_to_structure` can do without.
OPTIONAL_HEADINGS = {"insertion_code"}


def structure_to_df(structure: gemmi.Structure) -> pd.DataFrame:
    """One row per atom, in the order of the structure. Each model counts its own."""
    try:
        atoms = gemmi.FlatStructure(structure)
    except RuntimeError:  # it has no room for names of 8 characters or more
        return _structure_to_df_by_atom(structure)
    if len(atoms.pos) == 0:
        return _structure_to_df_by_atom(structure)
    # gemmi 0.7.4 has no columns of these
    residues = [
        (r.seqid.num, r.seqid.icode.strip(), r.het_flag, len(r))
        for model in structure
        for chain in model
        for r in chain
    ]
    numbers, insertion_codes, het_flags, n_atoms = zip(*residues, strict=True)
    of_residue = np.repeat(np.arange(len(residues)), n_atoms)
    names, of_element = _element_codes(structure, atoms)
    elements = [gemmi.Element(name) for name in names]
    x, y, z = np.array(atoms.pos, np.float64).T
    sizes = [model.count_atom_sites() for model in structure]
    if len(sizes) == 1:
        index = pd.RangeIndex(sizes[0])
    else:
        index = pd.Index(np.concatenate([np.arange(size) for size in sizes]))
    columns = {
        "model": np.array(atoms.model_num, np.int64),
        "chain": _strings(atoms.chain_ids),
        "residue": _strings(atoms.residue_names),
        "residue_id": np.array(numbers, np.int64)[of_residue],
        "atom": _strings(atoms.atom_names),
        "element": _take([element.name for element in elements], of_element),
        "atomic_number": np.array([e.atomic_number for e in elements])[of_element],
        "atomic_weight": np.array([e.weight for e in elements])[of_element],
        "covalent_radius": np.array([e.covalent_r for e in elements])[of_element],
        "van_der_waals_radius": np.array([e.vdw_r for e in elements])[of_element],
        "heteroatom_flag": _take(*_numbered(het_flags), of_residue),
        "x": x,
        "y": y,
        "z": z,
        "charge": np.array(atoms.charge, np.int64),
        "occupancy": np.array(atoms.occ, np.float64),
        "b_isotropic": np.array(atoms.b_iso, np.float64),
        "insertion_code": _take(*_numbered(insertion_codes), of_residue),
    }
    df = pd.DataFrame(columns, columns=HEADINGS)
    df.index = index
    return df


def _codes(array: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The different strings of an array, and which of them each of its rows is.

    Each row holds the characters of a string. What follows a zero isn't part of it:
    gemmi 0.7.4 leaves anything there.
    """
    array = np.ascontiguousarray(array)
    width = array.nbytes // len(array)
    characters = array.view(np.uint8).reshape(-1, width)
    characters = characters * np.logical_and.accumulate(characters != 0, axis=1)
    # strings of 2 or 8 bytes are integers as well, which are faster to compare
    codes, unique = pd.factorize(characters.view(f"u{width}").reshape(-1))
    names = [name.decode() for name in np.asarray(unique).view(f"S{width}")]
    return names, codes


def _element_codes(
    structure: gemmi.Structure, atoms: gemmi.FlatStructure
) -> tuple[list[str], np.ndarray]:
    """The symbols of the elements, and which of them each atom is."""
    if hasattr(atoms, "element_names"):  # from gemmi 0.7.5
        return _codes(atoms.element_names)
    return _numbered(
        [
            atom.element.name
            for model in structure
            for chain in model
            for residue in chain
            for atom in residue
        ]
    )


def _numbered(strings: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """The different strings of a list, and which of them each item is."""
    codes = {name: code for code, name in enumerate(dict.fromkeys(strings))}
    return list(codes), np.fromiter(map(codes.__getitem__, strings), np.int64)


def _take(
    names: list[str], codes: np.ndarray, rows: np.ndarray | None = None
) -> pd.Series:
    """The string of each code; with `rows`, of the codes in those rows."""
    codes = codes if rows is None else codes[rows]
    return pd.Series(names).take(codes).reset_index(drop=True)


def _strings(array: np.ndarray) -> pd.Series:
    return _take(*_codes(array))


def _structure_to_df_by_atom(structure: gemmi.Structure) -> pd.DataFrame:
    """`structure_to_df` for names of any length: slower."""
    dfs = []

    for model in structure:
        data = [
            (
                model.num,
                cra.chain.name,
                cra.residue.name,
                cra.residue.seqid.num,
                cra.atom.name,
                cra.atom.element.name,
                cra.atom.element.atomic_number,
                cra.atom.element.weight,
                cra.atom.element.covalent_r,
                cra.atom.element.vdw_r,
                cra.residue.het_flag,
                cra.atom.pos.x,
                cra.atom.pos.y,
                cra.atom.pos.z,
                cra.atom.charge,
                cra.atom.occ,
                cra.atom.b_iso,
                cra.residue.seqid.icode.strip(),
            )
            for cra in model.all()
        ]
        df = pd.DataFrame(data, columns=HEADINGS)
        dfs.append(df)
    return pd.concat(dfs)


def df_to_structure(df: pd.DataFrame, structure_name: str = "") -> gemmi.Structure:
    """Helper function to convert a DataFrame to a gemmi.Structure.

    Models, chains and residues are in the order of their numbers and names. Atoms
    are of one residue if its name, number and insertion code are the same.
    """
    required_columns = set(HEADINGS) - OPTIONAL_HEADINGS
    if not required_columns.issubset(df.columns):
        missing = required_columns - set(df.columns)
        raise ValueError(f"Missing required columns: {missing}")
    if "insertion_code" not in df.columns:
        df = df.assign(insertion_code="")

    structure = gemmi.Structure()
    structure.name = structure_name
    if len(df) == 0:
        return structure

    # residues of one number are in the order of their first atoms
    residue_key = ["model", "chain", "residue_id", "insertion_code", "residue"]
    first_atom = df.groupby(residue_key, sort=False, dropna=False).ngroup().to_numpy()
    df = df.assign(_residue=first_atom)
    df = df.sort_values(["model", "chain", "residue_id", "_residue"], kind="stable")
    columns = [df[name].tolist() for name in ["_residue", *_WRITTEN]]
    elements = {name: gemmi.Element(name) for name in set(df["element"])}

    model: Any = None
    chain: Any = None
    residue: Any = None
    last_model = last_chain = last_residue = None
    # each is added once it is complete, as adding it makes a copy
    for (
        residue_number, model_number, chain_name, residue_name, residue_id,
        insertion_code, heteroatom_flag, atom_name, element, x, y, z, charge,
        occupancy, b_isotropic,
    ) in zip(*columns, strict=True):  # fmt: skip
        if residue_number != last_residue:
            is_new_model = model_number != last_model
            is_new_chain = is_new_model or chain_name != last_chain
            if residue is not None:
                chain.add_residue(residue)
                if is_new_chain:
                    model.add_chain(chain)
                if is_new_model:
                    structure.add_model(model)
            if is_new_model:
                model = gemmi.Model(model_number)
            if is_new_chain:
                chain = gemmi.Chain(chain_name)
            residue = gemmi.Residue()
            residue.name = residue_name
            residue.seqid.num = residue_id
            residue.seqid.icode = insertion_code or " "
            residue.het_flag = heteroatom_flag
            last_model, last_chain = model_number, chain_name
            last_residue = residue_number
        atom = gemmi.Atom()
        atom.name = atom_name
        atom.element = elements[element]
        atom.pos = gemmi.Position(x, y, z)
        atom.charge = charge
        atom.occ = occupancy
        atom.b_iso = b_isotropic
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    return structure


_WRITTEN = [
    "model",
    "chain",
    "residue",
    "residue_id",
    "insertion_code",
    "heteroatom_flag",
    "atom",
    "element",
    "x",
    "y",
    "z",
    "charge",
    "occupancy",
    "b_isotropic",
]
