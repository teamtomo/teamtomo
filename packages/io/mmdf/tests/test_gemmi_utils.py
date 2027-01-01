"""The table of a structure's atoms, and the structure of such a table."""

import gemmi
import numpy as np
import pandas as pd
import pytest

import mmdf
from mmdf import _gemmi_utils

# antibodies and proteases have residues between others: 52, 52A, 53
_INALATIONS = """\
ATOM      1  N   ALA A  52       1.000   1.000   1.000  1.00 10.00           N
ATOM      2  CA  ALA A  52       2.000   1.000   1.000  1.00 10.00           C
ATOM      3  CA  GLY A  52A      4.000   1.000   1.000  1.00 10.00           C
ATOM      4  CA  GLY A  52B      6.000   1.000   1.000  1.00 10.00           C
ATOM      5  CA  TYR A  53       8.000   1.000   1.000  1.00 10.00           C
HETATM    6 FE   HEM B   1       9.000   1.000   1.000  0.50 12.50          FE2+
END
"""


@pytest.fixture
def insertions(tmp_path):
    path = tmp_path / "insertions.pdb"
    path.write_text(_INALATIONS)
    return path


def structures():
    """Structures with one and several models, and with unusual names."""
    for n_models in (1, 3):
        structure = gemmi.Structure()
        for number in range(1, n_models + 1):
            model = gemmi.Model(number)
            for chain_name in ("A", "Bc", "A10"):
                chain = gemmi.Chain(chain_name)
                for i, (name, flag) in enumerate([("ALA", "A"), ("HOH", "H")]):
                    residue = gemmi.Residue()
                    residue.name = name
                    residue.seqid = gemmi.SeqId(i - 1, "AB"[i] if number == 2 else " ")
                    residue.het_flag = flag
                    for element, charge in (("C", 0), ("FE", 3), ("D", 0), ("X", -1)):
                        atom = gemmi.Atom()
                        atom.name = f"{element}'"
                        atom.element = gemmi.Element(element)
                        atom.charge = charge
                        atom.pos = gemmi.Position(0.1 * number, 1 / 3, -i)
                        atom.occ, atom.b_iso = 0.3, 1.1
                        residue.add_atom(atom)
                    chain.add_residue(residue)
                model.add_chain(chain)
            structure.add_model(model)
        yield structure


@pytest.mark.parametrize("structure", list(structures()), ids=["1 model", "3 models"])
def test_whole_columns_are_the_same_as_atom_by_atom(structure):
    df = _gemmi_utils.structure_to_df(structure)
    expected = _gemmi_utils._structure_to_df_by_atom(structure)
    pd.testing.assert_frame_equal(df, expected, check_exact=True)
    assert set(df["element"]) == {"C", "Fe", "D", "X"}


def test_files_are_the_same_as_atom_by_atom(test_data_directory):
    structure = gemmi.read_structure(str(test_data_directory / "1dat.cif.gz"))
    pd.testing.assert_frame_equal(
        _gemmi_utils.structure_to_df(structure),
        _gemmi_utils._structure_to_df_by_atom(structure),
        check_exact=True,
    )


def test_what_follows_the_end_of_a_name_is_left_out():
    rows = np.array([b"CA\0xy\0\0z", b"CA\0\0\0\0\0\0", b"N\0CA\0\0\0\0"], "S8")
    names, codes = _gemmi_utils._codes(rows.view(np.int8).reshape(3, 8))
    assert names == ["CA", "N"]
    assert codes.tolist() == [0, 0, 1]


def test_names_of_any_length(insertions, tmp_path):
    df = mmdf.read(insertions)
    df["chain"] = "longchainname" + df["chain"]
    mmdf.write(tmp_path / "long.cif", df)
    pd.testing.assert_frame_equal(mmdf.read(tmp_path / "long.cif"), df)


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_insertion_codes_round_trip(insertions, tmp_path, suffix):
    df = mmdf.read(insertions)
    assert df["residue_id"].tolist() == [52, 52, 52, 52, 53, 1]
    assert df["insertion_code"].tolist() == ["", "", "A", "B", "", ""]
    path = tmp_path / f"out{suffix}"
    mmdf.write(path, df)
    pd.testing.assert_frame_equal(mmdf.read(path), df)


def test_two_residues_of_one_number_stay_apart(insertions, tmp_path):
    """Crystals can have either of two residues in one place."""
    df = mmdf.read(insertions).assign(insertion_code="")
    mmdf.write(tmp_path / "out.cif", df)
    written = mmdf.read(tmp_path / "out.cif")
    assert written["residue"].tolist() == ["ALA", "ALA", "GLY", "GLY", "TYR", "HEM"]


def test_tables_without_insertion_codes_are_written(insertions, tmp_path):
    df = mmdf.read(insertions).query("insertion_code == ''")
    mmdf.write(tmp_path / "out.cif", df.drop(columns="insertion_code"))
    written = mmdf.read(tmp_path / "out.cif")
    pd.testing.assert_frame_equal(written, df.reset_index(drop=True))


def test_rows_in_any_order(insertions, tmp_path):
    """Chains and residues are sorted; the order of a residue's atoms is kept."""
    df = mmdf.read(insertions)
    order = np.array([5, 4, 3, 0, 1, 2])
    mmdf.write(tmp_path / "out.cif", df.iloc[order])
    written = mmdf.read(tmp_path / "out.cif")
    assert written["residue_id"].tolist() == [52, 52, 52, 52, 53, 1]
    assert written["x"].tolist() == [6.0, 1.0, 2.0, 4.0, 8.0, 9.0]


def test_missing_columns(insertions, tmp_path):
    df = mmdf.read(insertions).drop(columns=["x", "chain"])
    with pytest.raises(ValueError, match="Missing required columns"):
        mmdf.write(tmp_path / "out.cif", df)
