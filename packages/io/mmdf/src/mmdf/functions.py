"""functions provided by the package."""

import os
from pathlib import Path

import gemmi
import pandas as pd

from ._gemmi_utils import df_to_structure, structure_to_df
from ._pdb_utils import fetch_pdb


def read(file_or_pdb_id: os.PathLike | str, *, assembly: bool = True) -> pd.DataFrame:
    """Read a macromolecular structure into a pandas DataFrame.

    Parameters
    ----------
    file_or_pdb_id : os.PathLike
        Path to structure file, or PDB ID in format "pdb:<pdb_id>"
        (e.g., "pdb:1abc" to download from PDB)
    assembly : bool
        If True (default), build the file's first biological assembly, so a
        crystal structure gives the whole particle rather than its asymmetric unit:
        PDB 1dat (ferritin) deposits one chain of a 24-mer. Files that define no
        assembly are returned as deposited. Chain names are kept unless a chain is
        copied more than once, in which case every chain is numbered ("A" becomes
        "A1", "A2", ...). Copies of an atom that coincide on a symmetry axis are
        merged into one, with their occupancies summed (up to 1). If False, return
        the deposited coordinates.

    Returns
    -------
    pd.DataFrame
        One row per atom. A residue is the same as another if its `residue_id`,
        `insertion_code` (often empty) and name `residue` are.

    Examples
    --------
    Read from local file:
    >>> df = mmdf.read("structure.cif")

    Download from PDB (legacy 4-char ID):
    >>> df = mmdf.read("pdb:1abc")

    Download from PDB (extended 12-char ID):
    >>> df = mmdf.read("pdb:pdb_00001abc")

    Read the deposited coordinates (one ferritin chain) instead of the 24-mer:
    >>> df = mmdf.read("pdb:1dat", assembly=False)
    """
    filename_str = str(file_or_pdb_id)

    # Check for PDB ID format (case-insensitive)
    if filename_str.lower().startswith("pdb:"):
        pdb_id = filename_str[4:].strip()
        filepath = str(fetch_pdb(pdb_id))
    else:
        filepath = filename_str

    structure = gemmi.read_structure(filepath)
    if assembly and len(structure.assemblies) > 0:
        structure = _first_assembly(structure)
    return structure_to_df(structure)


def _first_assembly(structure: gemmi.Structure) -> gemmi.Structure:
    """Return the first biological assembly of ``structure`` (which is consumed)."""
    name = structure.assemblies[0].name
    # Dup keeps chain names; number them only if that leaves duplicate names
    kept_names = structure.clone()
    kept_names.transform_to_assembly(name, gemmi.HowToNameCopiedChain.Dup)
    if all(len({chain.name for chain in model}) == len(model) for model in kept_names):
        return kept_names
    structure.transform_to_assembly(name, gemmi.HowToNameCopiedChain.AddNumber)
    return structure


def write(
    filename: os.PathLike | str,
    df: pd.DataFrame,
    pdb_write_options: gemmi.PdbWriteOptions = None,
) -> None:
    """Write a pandas DataFrame to a macromolecular structure file.

    The format is chosen from the file suffix: ``.cif`` or ``.mmcif`` writes
    mmCIF, ``.pdb`` or ``.ent`` writes PDB. PDB format cannot hold chain names
    longer than two characters (e.g. "A10" from a large assembly); write mmCIF
    for those.

    Parameters
    ----------
    filename : os.PathLike | str
        The file to write the DataFrame to.
    df : pd.DataFrame
        The reference DataFrame containing the structure data.
    pdb_write_options : gemmi.PdbWriteOptions
        Optional PdbWriteOptions object to control the PDB output. See the
        gemmi documentation for more details. Ignored for mmCIF. Defaults to None.

    Returns
    -------
    None
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in _MMCIF_SUFFIXES + _PDB_SUFFIXES:
        raise ValueError(
            f"Cannot tell the format of {filename!s} from its suffix: use one of "
            f"{', '.join(_MMCIF_SUFFIXES + _PDB_SUFFIXES)}"
        )

    structure = df_to_structure(df)
    if suffix in _MMCIF_SUFFIXES:
        structure.setup_entities()
        structure.make_mmcif_document().write_file(str(filename))
        return

    if pdb_write_options is None:
        pdb_write_options = gemmi.PdbWriteOptions()
    try:
        structure.write_pdb(str(filename), pdb_write_options)
    except RuntimeError as e:
        if "too long" not in str(e):
            raise
        raise ValueError(f"{e}; write to a .cif file instead") from e


_MMCIF_SUFFIXES = (".cif", ".mmcif")
_PDB_SUFFIXES = (".pdb", ".ent")
