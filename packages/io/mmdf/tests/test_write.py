"""mmdf.write picks mmCIF or PDB from the suffix; read -> write -> read round-trips."""

import pandas as pd
import pytest

import mmdf


def _round_trip(df: pd.DataFrame, path) -> pd.DataFrame:
    mmdf.write(path, df)
    return mmdf.read(path)


def _assert_same_atoms(df: pd.DataFrame, df2: pd.DataFrame) -> None:
    # write groups atoms by chain, so compare in chain order
    df = df.sort_values(by="chain", kind="mergesort").reset_index(drop=True)
    df2 = df2.sort_values(by="chain", kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(df, df2)


@pytest.mark.parametrize("suffix", [".cif", ".mmcif", ".pdb", ".ent"])
def test_deposited_round_trip(ferritin_file, tmp_path, suffix):
    df = mmdf.read(ferritin_file, assembly=False)
    _assert_same_atoms(df, _round_trip(df, tmp_path / f"out{suffix}"))


def test_assembly_round_trips_through_mmcif(ferritin_24mer, tmp_path):
    df = ferritin_24mer
    assert df["chain"].nunique() == 24
    df2 = _round_trip(df, tmp_path / "out.cif")
    assert set(df2["chain"]) == set(df["chain"])
    _assert_same_atoms(df, df2)


def test_assembly_round_trips_through_pdb_when_chain_names_fit(
    ferritin_24mer, tmp_path
):
    df = ferritin_24mer
    df = df[df["chain"].str.len() <= 2]  # A1..A9
    assert df["chain"].nunique() == 9
    _assert_same_atoms(df, _round_trip(df, tmp_path / "out.pdb"))


def test_pdb_rejects_long_chain_names_and_points_to_mmcif(ferritin_file, tmp_path):
    df = mmdf.read(ferritin_file, assembly=False).head(3).assign(chain="A10")
    with pytest.raises(ValueError, match=r"A10.*\.cif"):
        mmdf.write(tmp_path / "out.pdb", df)


def test_unknown_suffix_raises(ferritin_file, tmp_path):
    df = mmdf.read(ferritin_file, assembly=False)
    with pytest.raises(ValueError, match="suffix"):
        mmdf.write(tmp_path / "out.txt", df)


def test_more_atoms_than_pdb_serial_numbers_round_trip(ferritin_file, tmp_path):
    """PDB serial numbers have five digits: atoms after the 99,999th are kept too."""
    atoms_per_chain = 20_000
    n_atoms = 100_001
    atom = mmdf.read(ferritin_file, assembly=False).iloc[[0]]
    df = atom.loc[atom.index.repeat(n_atoms)].reset_index(drop=True)
    index = df.index.to_numpy()
    df["chain"] = [f"A{i}" for i in index // atoms_per_chain]
    df["residue_id"] = index % atoms_per_chain // 1000 + 1
    df["x"] = index % 1000 * 1.0
    df["y"] = index // 1000 * 1.0
    _assert_same_atoms(df, _round_trip(df, tmp_path / "out.pdb"))


@pytest.mark.slow
def test_ribosome_round_trips_through_pdb(test_data_directory, tmp_path):
    """PDB 4v6x, 237,685 atoms."""
    df = mmdf.read(test_data_directory / "4v6x.cif")
    _assert_same_atoms(df, _round_trip(df, tmp_path / "out.pdb"))
