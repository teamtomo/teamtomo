"""The Mojo package ``mmdf`` reads and writes structures as gemmi does."""

import gzip
import pathlib

import gemmi
import numpy as np
import pytest

pytest.importorskip("max")
build = pytest.importorskip("teamtomo_mojo_utils.build")

PACKAGE_DIR = pathlib.Path(__file__).parents[3] / "mojo" / "mmdf"
TESTS_DIR = pathlib.Path(__file__).parent / "_mojo"


@pytest.fixture(scope="module")
def mojo():
    return build.load_extension("mmdf_test", TESTS_DIR, [PACKAGE_DIR / "src"])


@pytest.fixture(scope="module")
def ferritin(ferritin_file, tmp_path_factory):
    path = tmp_path_factory.mktemp("ferritin") / "1dat.cif"
    path.write_bytes(gzip.decompress(ferritin_file.read_bytes()))
    return path


TEXTS = ("chain", "residue", "insertion_code", "atom", "alternate", "element")


def read_with_mojo(mojo, path, assembly):
    columns = dict(mojo.read_columns(str(path), assembly))
    for name in TEXTS:
        unique, codes = columns[name]
        columns[name] = [unique[code] for code in codes]
    return columns


def read_with_gemmi(path, assembly):
    structure = gemmi.read_structure(str(path))
    if assembly and len(structure.assemblies) > 0:
        # as mmdf.read does: chains are numbered only if some have the same name
        name = structure.assemblies[0].name
        named = structure.clone()
        named.transform_to_assembly(name, gemmi.HowToNameCopiedChain.Dup)
        if any(len({chain.name for chain in model}) < len(model) for model in named):
            how = gemmi.HowToNameCopiedChain.AddNumber
            structure.transform_to_assembly(name, how)
        else:
            structure = named
    rows = [
        (model.num, chain.name, residue.name, residue.seqid.num,
         residue.seqid.icode.strip(), atom.name, atom.altloc.strip("\0"),
         atom.element.name, residue.het_flag == "H", *atom.pos.tolist(),
         atom.charge, atom.occ, atom.b_iso)
        for model in structure for chain in model for residue in chain
        for atom in residue
    ]  # fmt: skip
    names = ("model", "chain", "residue", "residue_id", "insertion_code", "atom",
             "alternate", "element", "is_heteroatom", "x", "y", "z", "charge",
             "occupancy", "b_isotropic")  # fmt: skip
    return dict(zip(names, map(list, zip(*rows, strict=True)), strict=True))


def assert_same(columns, expected, decimals=9):
    assert columns.keys() == expected.keys()
    for name, values in expected.items():
        if name in ("x", "y", "z"):
            np.testing.assert_allclose(
                columns[name], values, rtol=0, atol=0.6 * 10.0**-decimals, err_msg=name
            )
        elif name in ("occupancy", "b_isotropic"):  # which gemmi has as float32
            np.testing.assert_allclose(
                columns[name], values, rtol=1e-6, atol=0.0051, err_msg=name
            )
        else:
            assert columns[name] == values, name


def assert_reads_as_gemmi(mojo, path, assembly=False):
    columns = read_with_mojo(mojo, path, assembly)
    assert_same(columns, read_with_gemmi(path, assembly))
    return columns


@pytest.mark.parametrize("assembly", [False, True])
def test_ferritin(mojo, ferritin, tmp_path, assembly):
    columns = assert_reads_as_gemmi(mojo, ferritin, assembly)
    assert len(set(columns["chain"])) == (24 if assembly else 1)
    for suffix in (".cif", ".pdb") if not assembly else (".cif",):
        written = tmp_path / f"written{suffix}"
        mojo.rewrite(str(ferritin), str(written), assembly)
        assert_same(columns, read_with_gemmi(written, False), decimals=3)


@pytest.mark.slow
def test_ribosome(mojo, test_data_directory):
    """PDB 4v6x, 237,685 atoms, which several threads read."""
    assert_reads_as_gemmi(mojo, test_data_directory / "4v6x.cif", True)


TAGS = (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
    "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
    "B_iso_or_equiv pdbx_formal_charge auth_seq_id auth_comp_id auth_asym_id "
    "auth_atom_id pdbx_PDB_model_num"
).split()


def cif(rows, tags=TAGS, after=""):
    names = "".join(f"_atom_site.{tag}\n" for tag in tags)
    return f"data_TEST\n#\nloop_\n{names}{rows}{after}"


def row(**values):
    """An atom; what isn't said is the same for all."""
    given = {
        "group_PDB": "ATOM", "id": 1, "type_symbol": "C", "label_atom_id": "CA",
        "label_alt_id": ".", "label_comp_id": "ALA", "label_asym_id": "A",
        "label_entity_id": 1, "label_seq_id": 1, "pdbx_PDB_ins_code": "?",
        "Cartn_x": "1.5", "Cartn_y": "-2.25", "Cartn_z": "3.125", "occupancy": "1.0",
        "B_iso_or_equiv": "12.5", "pdbx_formal_charge": "?", "auth_seq_id": 5,
        "auth_comp_id": "ALA", "auth_asym_id": "B", "auth_atom_id": "CA",
        "pdbx_PDB_model_num": 1,
    }  # fmt: skip
    return " ".join(str(value) for value in (given | values).values()) + "\n"


CIF_CASES = {
    "plain": cif(row() + row(auth_seq_id=-6)),
    "nothing_given": cif(
        row(occupancy="?", B_iso_or_equiv=".", group_PDB="HETATM", label_alt_id="B")
    ),
    "numbers": cif(
        row(occupancy="0.50(3)", B_iso_or_equiv="1.2E1", Cartn_x="+12.3456789012345678")
        + row(Cartn_x=".5", Cartn_y="-0", Cartn_z="7.", pdbx_formal_charge="-2")
        + row(Cartn_x="-1.5e-3", pdbx_formal_charge="+1")
    ),
    "no_author_names": cif(
        row(auth_seq_id="?", auth_comp_id="?", auth_asym_id="?", auth_atom_id="?")
    ),
    "insertion_codes": cif(
        row(pdbx_PDB_ins_code="A") + row(auth_seq_id="52B") + row(auth_seq_id="52")
    ),
    "elements": cif(
        "".join(
            row(type_symbol=symbol) for symbol in ("FE", "zn", "D", "X", "?", "'Cl'")
        )
    ),
    "quotes": cif(
        row(auth_atom_id="\"O5'\"", auth_asym_id="'B 1'")
        + row(auth_atom_id="O5'", auth_asym_id="'B'1'")
    ),
    "tabs": cif(row().replace(" ", " \t ")),
    "indented": cif(row() * 3).replace("\n", "\n   ").replace("   loop_", "loop_"),
    "windows": cif(row() * 3).replace("\n", "\r\n"),
    "several_lines": cif(row().replace(" ALA", "\nALA", 1) + row()),
    "two_atoms_on_a_line": cif(row().strip() + " " + row()),
    "text_block": cif(row(auth_asym_id="\n;CC\n;\n") + row()),
    "comments": cif(row() + "# a comment ' \n\n" + row().strip() + " # another\n"),
    "without_last_line_break": cif(row() + row().strip()),
    "upper_case": cif(row()).replace("_atom_site.", "_ATOM_SITE.")
    .replace("loop_", "LOOP_"),
    "another_block": cif(row(), after="data_OTHER\n_cell.length_a 5\n"),
    "another_table": cif(row(), after="loop_\n_a.b\n1\n2\n"),
    "other_order": cif(
        "3 2 1 C CA ALA A 9 1 30\n",
        tags="Cartn_z Cartn_y Cartn_x type_symbol label_atom_id label_comp_id "
        "label_asym_id auth_seq_id occupancy B_iso_or_equiv id label_alt_id".split(),
    ).replace("30\n", "30 1 .\n"),
    "apart": cif(
        row(auth_asym_id="A", auth_seq_id=1) + row(auth_asym_id="B", auth_seq_id=1)
        + row(auth_asym_id="A", auth_seq_id=2) + row(auth_asym_id="A", auth_seq_id=3)
        + row(auth_asym_id="A", auth_seq_id=2, auth_atom_id="CB")
        + row(auth_asym_id="A", auth_seq_id=2, auth_comp_id="GLY")
        + row(auth_asym_id="B", auth_seq_id=1, auth_atom_id="CB")
    ),
    "models": cif(
        row(pdbx_PDB_model_num=3) + row(pdbx_PDB_model_num=1)
        + row(pdbx_PDB_model_num=3, auth_atom_id="CB")
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", CIF_CASES)
def test_mmcif(mojo, tmp_path, case):
    path = tmp_path / "file.cif"
    path.write_bytes(CIF_CASES[case].encode())
    assert_reads_as_gemmi(mojo, path)


@pytest.mark.parametrize("case", ["apart", "several_lines", "insertion_codes"])
def test_many_threads_read_as_one(mojo, tmp_path, case):
    """Enough rows that each of several threads gets some."""
    rows = CIF_CASES[case].split("auth_atom_id\n_atom_site.pdbx_PDB_model_num\n")[1]
    path = tmp_path / "file.cif"
    path.write_text(cif(rows * 3000))
    assert_reads_as_gemmi(mojo, path)


def assembly_cif(generators, operators, rows):
    """A file with an assembly: operators are translations along x."""
    matrix = "".join(
        f"_pdbx_struct_oper_list.matrix[{i}][{j}]\n" for i in (1, 2, 3)
        for j in (1, 2, 3)
    ) + "".join(f"_pdbx_struct_oper_list.vector[{i}]\n" for i in (1, 2, 3))  # fmt: skip
    cell = "".join(f"_cell.length_{axis} 90\n" for axis in "abc")
    cell += "".join(f"_cell.angle_{angle} 90\n" for angle in ("alpha", "beta", "gamma"))
    return cif(rows, after=cell) + (
        "loop_\n_pdbx_struct_assembly.id\n_pdbx_struct_assembly.details\n"
        "_pdbx_struct_assembly.method_details\n"
        "_pdbx_struct_assembly.oligomeric_details\n"
        "_pdbx_struct_assembly.oligomeric_count\n"
        "1 author_defined_assembly ? trimeric 3\n"
        "loop_\n_pdbx_struct_assembly_gen.assembly_id\n"
        "_pdbx_struct_assembly_gen.oper_expression\n"
        "_pdbx_struct_assembly_gen.asym_id_list\n"
        + "".join(f"1 '{names}' {chains}\n" for names, chains in generators)
        + "loop_\n_pdbx_struct_oper_list.id\n_pdbx_struct_oper_list.type\n"
        + matrix
        + "".join(
            f"{name} 'a translation' 1 0 0 0 1 0 0 0 1 {shift} 0 0\n"
            for name, shift in operators.items()
        )
    )


# gemmi tells the images of an atom by its serial number
ROWS = (
    row(id=1, label_asym_id="A", auth_asym_id="A", occupancy="0.3", Cartn_x="7")
    + row(id=2, label_asym_id="W", auth_asym_id="A", auth_seq_id=9, Cartn_x="20",
          Cartn_y="30")
    + row(id=3, label_asym_id="B", auth_asym_id="B", Cartn_x="60",
          Cartn_z="-40")
)  # fmt: skip


@pytest.mark.parametrize(
    "generators, operators",
    [
        ([("1", "A,B,W")], {1: 0}),
        ([("1", "A,W")], {1: 0}),
        ([("2", "A,B")], {1: 0, 2: 10}),
        ([("1,2", "A,B,W")], {1: 0, 2: 10}),
        ([("1-3", "A")], {1: 0, 2: 10, 3: 20}),
        ([("1,2", "A"), ("1", "B"), ("1,2,3", "W")], {1: 0, 2: 10, 3: 20}),
        ([("1", "A"), ("1", "W"), ("2", "B")], {1: 0, 2: 10}),
        ([("P,2", "A")], {"P": 0, 2: 10}),
        # images of an atom that are merged, and some that are too far apart
        ([("1,2", "A,B")], {1: 0, 2: 0.15}),
        ([("1,2", "A,B")], {1: 0, 2: 0.25}),
        ([("1,2,3", "A,B")], {1: 0, 2: 0.15, 3: 0.3}),
        ([("1,2,3", "A,B")], {1: 0, 2: 0.15, 3: -0.15}),
    ],
)
def test_assemblies(mojo, tmp_path, generators, operators):
    path = tmp_path / "file.cif"
    path.write_text(assembly_cif(generators, operators, ROWS))
    assert_reads_as_gemmi(mojo, path, assembly=True)


def test_products_of_operators(mojo, tmp_path):
    """(1,2)(3,4) is four operators. gemmi 0.7.4 takes it for the first two."""
    path = tmp_path / "file.cif"
    shifts = {1: 0, 2: 10, 3: 100, 4: 200}
    path.write_text(assembly_cif([("(1,2)(3,4)", "A")], shifts, ROWS))
    columns = read_with_mojo(mojo, path, True)
    assert columns["x"] == [107, 207, 117, 217]
    assert columns["chain"] == ["A1", "A2", "A3", "A4"]


def line(
    record="ATOM  ", serial="    1", name=" CA ", alternate=" ", residue="ALA",
    chain=" A", number="   1", code=" ", x="   1.000", y="   2.000",
    rest="  1.00 10.00", element=" C", charge="  ",
):  # fmt: skip
    return (
        f"{record}{serial} {name}{alternate}{residue}{chain}{number}{code}   "
        f"{x}{y}  -3.000{rest}          {element}{charge}\n"
    )


PDB_CASES = {
    "plain": line() + line(number="   2") + "TER\n" + line(record="HETATM", chain=" B"),
    "nothing_given": line(rest=" " * 12),
    "short_lines": line()[:54] + "\n" + line()[:60] + "\n" + line()[:66] + "\n",
    "without_elements": "".join(
        line(name=name, element="  ")
        for name in (" CA ", "1HB ", "HG21", "FE  ", "ZN  ", "CA  ", " OXT", "HO5'")
    ),
    "charges": line(charge="2+") + line(charge="1-") + line(charge="+2"),
    "chains": line(chain="AB") + line(chain="  ") + line(chain=" 1") + line(chain=" A"),
    "residue_numbers": "".join(
        line(number=number) for number in ("9999", "A000", "ZZZZ", "-999")
    ),
    "insertion_codes": line(number="  52") + line(number="  52", code="A"),
    "alternate_places": line(alternate="A") + line(alternate="B"),
    "water_after_all": line() + line(chain=" B") + "TER\n" + line(residue="HOH"),
    "models": "MODEL        3\n" + line() + "ENDMDL\nMODEL        1\n"
    + line(chain=" B") + "ENDMDL\nEND\n",
    "after_the_end": line() + "END\n" + line(),
    "windows": (line() + line()).replace("\n", "\r\n"),
    "anisotropic": line() + line(record="ANISOU") + line(name=" CB "),
}  # fmt: skip


@pytest.mark.parametrize("case", PDB_CASES)
def test_pdb(mojo, tmp_path, case):
    path = tmp_path / "file.pdb"
    path.write_bytes(PDB_CASES[case].encode())
    assert_reads_as_gemmi(mojo, path)


def test_residue_numbers_after_the_upper_case_ones(mojo, tmp_path):
    """gemmi 0.7.4 takes a000 for A000."""
    path = tmp_path / "file.pdb"
    path.write_text(line(number="ZZZZ") + line(number="a000"))
    first = 10_000 + 26 * 36**3
    columns = read_with_mojo(mojo, path, False)
    assert columns["residue_id"] == [first - 1, first]


def test_many_models_read_by_many_threads(mojo, tmp_path):
    path = tmp_path / "file.pdb"
    path.write_text(
        "".join(
            f"MODEL     {number:4d}\n{line() * 700}ENDMDL\n" for number in range(1, 41)
        )
    )
    columns = assert_reads_as_gemmi(mojo, path)
    assert len(set(columns["model"])) == 40


def test_assembly_of_a_pdb_file(mojo, tmp_path):
    remark = "REMARK 350 BIOMOLECULE: 1\nREMARK 350 APPLY THE FOLLOWING TO CHAINS: A,\n"
    remark += "REMARK 350                    AND CHAINS: B\n"
    for number, shift in ((1, 0), (2, 30)):
        for i in range(3):
            values = [float(i == j) for j in range(3)] + [shift * (i == 0)]
            remark += f"REMARK 350   BIOMT{i + 1} {number:3d}"
            remark += "".join(f" {value:9.6f}" for value in values[:3])
            remark += f"{values[3]:15.5f}\n"
    remark += "REMARK 350 BIOMOLECULE: 2\nREMARK 350 APPLY THE FOLLOWING TO CHAINS: C\n"
    path = tmp_path / "file.pdb"
    cell = "CRYST1   90.000   90.000   90.000  90.00  90.00  90.00 P 1           1\n"
    path.write_text(
        remark
        + cell
        + "".join(
            line(
                serial=f"{i + 1:5d}",
                chain=f" {name}",
                x=f"{20 * i:8.3f}",
                y=f"{9 * i:8.3f}",
            )
            for i, name in enumerate("ABC")
        )
    )
    columns = assert_reads_as_gemmi(mojo, path, assembly=True)
    assert columns["chain"] == ["A1", "B1", "A2", "B2"]


@pytest.mark.parametrize("suffix", ["cif", "pdb"])
@pytest.mark.parametrize("case", sorted(CIF_CASES))
def test_written_files(mojo, tmp_path, case, suffix):
    """What is written, gemmi reads as the same atoms, and so does Mojo."""
    path, written = tmp_path / "file.cif", tmp_path / f"written.{suffix}"
    path.write_bytes(CIF_CASES[case].encode())
    columns = read_with_mojo(mojo, path, False)
    try:
        mojo.rewrite(str(path), str(written), False)
    except Exception as error:
        assert suffix == "pdb" and max(map(len, columns["chain"])) > 2
        assert "write to a .cif file" in str(error)
        return
    assert_same(columns, read_with_gemmi(written, False), decimals=3)
    assert_same(columns, read_with_mojo(mojo, written, False), decimals=3)


def test_long_numbers_in_pdb_files(mojo, tmp_path):
    """Serial numbers go on after 99999, and residue numbers after 9999."""
    rows = "".join(row(auth_seq_id=i // 8 + 1) for i in range(100_010))
    path, written = tmp_path / "file.cif", tmp_path / "written.pdb"
    path.write_text(cif(rows))
    mojo.rewrite(str(path), str(written), False)
    assert written.read_text().splitlines()[99_999].startswith("ATOM  A0000")
    columns = read_with_mojo(mojo, written, False)
    assert columns["residue_id"] == [i // 8 + 1 for i in range(100_010)]


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "no atoms"),
        ("data_X\n_cell.length_a 5\n", "no atoms"),
        ("nothing of the kind\n", "no atoms"),
        (cif(""), "no atoms"),
        (cif(row() + "ATOM 2 C\n"), "line 26: the atom has too few values"),
        (cif(row(Cartn_x="far")), "line 25: the atom's position is not a number"),
        (cif(row(auth_seq_id="five")), "line 25: the residue's number is not one"),
        (cif(row()).replace("Cartn_y", "y"), "no cartn_y column"),
        (line() + line(x="   x.xxx"), "line 2: the atom's position"),
        (line()[:40], "line 1: the line of the atom is too short"),
    ],
)
def test_what_is_refused(mojo, tmp_path, text, message):
    path = tmp_path / "some.file"
    path.write_text(text)
    with pytest.raises(Exception, match=message) as error:
        mojo.read_columns(str(path), True)
    assert "some.file" in str(error.value)


def test_files_of_gzip_are_refused(mojo, ferritin_file):
    with pytest.raises(Exception, match="gzip"):
        mojo.read_columns(str(ferritin_file), True)


def test_damaged_files(mojo, tmp_path):
    """Whatever is cut off or changed, there are atoms or an error, not a crash."""
    path = tmp_path / "file"
    rng = np.random.default_rng(0)
    whole_cif = assembly_cif([("1,2", "A,B,W")], {1: 0, 2: 10}, ROWS).encode()
    whole_pdb = "".join(PDB_CASES.values()).encode()
    for i in range(1500):
        damaged = bytearray(whole_cif if i % 2 else whole_pdb)
        for _ in range(rng.integers(1, 4)):
            damaged[rng.integers(len(damaged))] = rng.integers(256)
        if i % 5 == 0:
            del damaged[rng.integers(len(damaged)) :]
        path.write_bytes(damaged)
        try:
            mojo.read_columns(str(path), True)
        except Exception as error:
            assert str(path) in str(error)


@pytest.mark.parametrize(
    "test", sorted(path.name for path in (PACKAGE_DIR / "tests").glob("test_*.mojo"))
)
def test_mojo_tests_pass(test):
    mojo_run = pytest.importorskip("mojo.run")
    args = ["run", "-I", str(PACKAGE_DIR / "src"), str(PACKAGE_DIR / "tests" / test)]
    result = mojo_run.subprocess_run_mojo(args, capture_output=True, check=False)
    assert result.returncode == 0, (result.stdout + result.stderr).decode()
