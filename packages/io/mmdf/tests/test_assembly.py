import numpy as np
import pytest

import mmdf

# Asymmetric unit of one ALA (chain A) plus one water (chain B) on the z axis,
# with a C3 assembly about z. The water lies on the symmetry axis at occupancy 1/3,
# so its three copies coincide and merge into one full atom. gemmi 0.7 ignores
# _pdbx_struct_assembly unless all four of its columns below are present.
_C3_CIF = """\
data_TEST
_cell.length_a 50
_cell.length_b 50
_cell.length_c 50
_cell.angle_alpha 90
_cell.angle_beta 90
_cell.angle_gamma 90
_symmetry.space_group_name_H-M 'P 1'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 10.0 0.0 1.0 1.0 20.0 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 11.0 1.0 2.0 1.0 20.0 1 A 1
ATOM 3 C C . ALA A 1 1 ? 12.0 0.0 3.0 1.0 20.0 1 A 1
HETATM 4 O O . HOH B 2 . ? 0.0 0.0 5.0 0.33 30.0 2 A 1
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
_pdbx_struct_assembly.method_details
_pdbx_struct_assembly.oligomeric_details
_pdbx_struct_assembly.oligomeric_count
1 author_defined_assembly ? trimeric 3
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 1,2,3 A,B
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1 0 0 0 0 1 0 0 0 0 1 0
2 'point symmetry operation' -0.5 -0.8660254038 0 0 0.8660254038 -0.5 0 0 0 0 1 0
3 'point symmetry operation' -0.5 0.8660254038 0 0 -0.8660254038 -0.5 0 0 0 0 1 0
"""


@pytest.fixture
def c3_file(tmp_path):
    path = tmp_path / "c3.cif"
    path.write_text(_C3_CIF)
    return path


def test_deposited_model_is_read_by_default(c3_file):
    df = mmdf.read(c3_file)
    assert len(df) == 4
    assert set(df["chain"]) == {"A"}


def test_assembly_expands_chains(c3_file):
    df = mmdf.read(c3_file, assembly="1")
    assert list(df.columns) == list(mmdf.read(c3_file).columns)

    protein = df[df["residue"] == "ALA"]
    assert protein["chain"].value_counts().to_dict() == {"A1": 3, "A2": 3, "A3": 3}
    xyz = protein[["x", "y", "z"]].to_numpy()
    np.testing.assert_allclose(xyz.mean(axis=0), [0.0, 0.0, 2.0], atol=1e-6)
    # the three N atoms are the deposited one rotated by 0, 120 and 240 degrees
    n_xyz = protein.loc[protein["atom"] == "N", ["x", "y", "z"]].to_numpy()
    y = 10 * np.sqrt(3) / 2
    expected = [[10.0, 0.0, 1.0], [-5.0, y, 1.0], [-5.0, -y, 1.0]]
    np.testing.assert_allclose(n_xyz, expected, atol=1e-6)


def test_atoms_on_symmetry_axis_merge_and_keep_total_occupancy(c3_file):
    df = mmdf.read(c3_file, assembly="1")
    water = df[df["residue"] == "HOH"]
    assert len(water) == 1
    assert water["occupancy"].item() == pytest.approx(0.99)


def test_unknown_assembly_raises(c3_file):
    with pytest.raises(ValueError, match="unknown assembly '2'"):
        mmdf.read(c3_file, assembly="2")
