"""Atoms as the text of mmCIF and PDB files."""

from std.math import ceildiv, isfinite

from max.algorithm import parallelize

from .atoms import Atoms

comptime ROWS_PER_CHUNK = 4096
comptime CIF_HEADER = """data_structure
#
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
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
"""


def to_cif(atoms: Atoms, threads: Int) raises -> String:
    """The text of an mmCIF file."""
    atoms.check()
    _check_finite(atoms)
    # the same for all atoms of a name
    var chains = _values(atoms.chain.unique)
    var residues = _values(atoms.residue.unique)
    var insertions = _values(atoms.insertion_code.unique)
    var names = _values(atoms.atom.unique)
    var alternates = _values(atoms.alternate.unique)
    var elements = _values([name.upper() for name in atoms.element.unique])
    var n = len(atoms)
    var chunks = List[String](length=ceildiv(n, ROWS_PER_CHUNK), fill=String())
    var into = chunks.unsafe_ptr()

    def write_rows(
        k: Int,
    ) {
        imm atoms,
        imm n,
        imm chains,
        imm residues,
        imm insertions,
        imm names,
        imm alternates,
        imm elements,
        imm into,
    }:
        var text = String(capacity_bytes=ROWS_PER_CHUNK * 96)
        for i in range(k * ROWS_PER_CHUNK, min((k + 1) * ROWS_PER_CHUNK, n)):
            text += "HETATM " if atoms.is_heteroatom[i] else "ATOM "
            text.write(i + 1, " ")
            text += elements[Int(atoms.element.codes[i])]
            text += names[Int(atoms.atom.codes[i])]
            text += alternates[Int(atoms.alternate.codes[i])]
            text += residues[Int(atoms.residue.codes[i])]
            text += chains[Int(atoms.chain.codes[i])]
            text += "? . "
            text += insertions[Int(atoms.insertion_code.codes[i])]
            _write_fixed(text, atoms.x[i], 3, 0)
            text += " "
            _write_fixed(text, atoms.y[i], 3, 0)
            text += " "
            _write_fixed(text, atoms.z[i], 3, 0)
            text += " "
            _write_fixed(text, atoms.occupancy[i], 3, 0)
            text += " "
            _write_fixed(text, atoms.b_isotropic[i], 2, 0)
            text += " "
            if atoms.charge[i] == 0:
                text += "?"
            else:
                text.write(atoms.charge[i])
            text.write(" ", atoms.residue_id[i], " ")
            text += chains[Int(atoms.chain.codes[i])]
            text.write(atoms.model[i], "\n")
        into[unsafe_offset=k] = text^

    _for_all(write_rows, len(chunks), threads)
    var text = String(CIF_HEADER)
    for chunk in chunks:
        text += chunk
    text += "#\n"
    return text^


def _values(strings: List[String]) -> List[String]:
    """Strings as values of an mmCIF file, and a blank after each."""
    var values = List[String]()
    for string in strings:
        values.append(String(_quoted(string), " "))
    return values^


def _quoted(string: String) -> String:
    if string.byte_length() == 0:
        return "?"
    var bytes = string.as_bytes()
    var first = Int(bytes[0])
    var is_plain = True
    for byte in bytes:
        is_plain = is_plain and byte > 32
    # what starts a name, a comment, quotes or several lines; $ [ ] are reserved
    for special in [95, 35, 34, 39, 59, 36, 91, 93]:
        is_plain = is_plain and first != special
    var lower = string.lower()
    for word in ["data_", "save_", "loop_", "stop_", "global_"]:
        is_plain = is_plain and not lower.startswith(word)
    if is_plain and string != "." and string != "?":
        return string
    if "' " not in string and "\n" not in string:
        return String("'", string, "'")
    if '" ' not in string and "\n" not in string:
        return String('"', string, '"')
    return String("\n;", string, "\n;")


def to_pdb(atoms: Atoms, threads: Int) raises -> String:
    """The text of a PDB file, if the names and numbers fit into one."""
    atoms.check()
    _check_finite(atoms)
    _check_names(atoms.chain.unique, 2, "chain")
    _check_names(atoms.residue.unique, 3, "residue")
    _check_names(atoms.atom.unique, 4, "atom")
    _check_names(atoms.insertion_code.unique, 1, "insertion code")
    _check_names(atoms.alternate.unique, 1, "alternate place")
    var n = len(atoms)
    for i in range(n):
        for value in [atoms.x[i], atoms.y[i], atoms.z[i]]:
            if not -999.9995 < value < 9999.9995:
                raise Error(
                    "a PDB file can't hold the position ",
                    value,
                    "; write to a .cif file instead",
                )
        if not -999 <= atoms.residue_id[i] < 10000 + 2 * 26 * 36**3:
            raise Error(
                "a PDB file can't hold the residue number ",
                atoms.residue_id[i],
                "; write to a .cif file instead",
            )
    # the last atom of each chain's polymer, which TER follows
    var ends = List[Bool](length=n, fill=False)
    var last = -1
    var has_models = False
    for i in range(n):
        if i > 0 and (
            atoms.model[i] != atoms.model[i - 1]
            or atoms.chain.codes[i] != atoms.chain.codes[i - 1]
        ):
            if last >= 0:
                ends[last] = True
            last = -1
            has_models = has_models or atoms.model[i] != atoms.model[i - 1]
        if not atoms.is_heteroatom[i]:
            last = i
    if last >= 0:
        ends[last] = True
    has_models = has_models or (n > 0 and atoms.model[0] != 1)

    var chunks = List[String](length=ceildiv(n, ROWS_PER_CHUNK), fill=String())
    var into = chunks.unsafe_ptr()

    def write_rows(
        k: Int,
    ) {imm atoms, imm n, imm ends, imm has_models, imm into}:
        var text = String(capacity_bytes=ROWS_PER_CHUNK * 84)
        for i in range(k * ROWS_PER_CHUNK, min((k + 1) * ROWS_PER_CHUNK, n)):
            if has_models and (i == 0 or atoms.model[i] != atoms.model[i - 1]):
                if i > 0:
                    text += "ENDMDL\n"
                text += "MODEL     "
                _write_right(text, String(atoms.model[i]), 4)
                text += "\n"
            text += "HETATM" if atoms.is_heteroatom[i] else "ATOM  "
            text += _hybrid(i + 1, 5)
            text += " "
            var element = atoms.element[i].upper()
            ref name = atoms.atom[i]
            var size = name.byte_length()
            # the symbol ends in the second column
            if size < 4 and not (
                element.byte_length() == 2 and name.upper().startswith(element)
            ):
                text += " "
                size += 1
            text += name
            _write_blanks(text, 4 - size)
            _write_right(text, atoms.alternate[i], 1)
            _write_right(text, atoms.residue[i], 3)
            _write_right(text, atoms.chain[i], 2)
            text += _hybrid(Int(atoms.residue_id[i]), 4)
            _write_right(text, atoms.insertion_code[i], 1)
            text += "   "
            _write_fixed(text, atoms.x[i], 3, 8)
            _write_fixed(text, atoms.y[i], 3, 8)
            _write_fixed(text, atoms.z[i], 3, 8)
            _write_fixed(text, min(atoms.occupancy[i], 999.99), 2, 6)
            _write_fixed(
                text, max(-99.99, min(atoms.b_isotropic[i], 999.99)), 2, 6
            )
            text += "          "
            _write_right(text, element, 2)
            var charge = atoms.charge[i]
            if charge != 0 and -10 < charge < 10:
                text.write(abs(charge), "+" if charge > 0 else "-")
            else:
                text += "  "
            text += "\n"
            if ends[i]:
                text += "TER\n"
        into[unsafe_offset=k] = text^

    _for_all(write_rows, len(chunks), threads)
    var text = String()
    for chunk in chunks:
        text += chunk
    if has_models:
        text += "ENDMDL\n"
    text += "END\n"
    return text^


def _for_all[F: def(Int) -> None](work: F, n: Int, threads: Int):
    if n > 1 and threads > 1:
        parallelize(work, n, min(threads, n))
    else:
        for i in range(n):
            work(i)


def _check_finite(atoms: Atoms) raises:
    for i in range(len(atoms)):
        if not (
            isfinite(atoms.x[i])
            and isfinite(atoms.y[i])
            and isfinite(atoms.z[i])
            and isfinite(atoms.occupancy[i])
            and isfinite(atoms.b_isotropic[i])
        ):
            raise Error(
                "atom ", i, " has a position or value that isn't finite"
            )


def _check_names(names: List[String], size: Int, what: String) raises:
    for name in names:
        if name.byte_length() > size:
            raise Error(
                "a PDB file can't hold the ",
                what,
                " name ",
                name,
                ", which is longer than ",
                size,
                "; write to a .cif file instead",
            )


def _write_blanks(mut text: String, n: Int):
    for _ in range(n):
        text += " "


def _write_right(mut text: String, value: String, width: Int):
    _write_blanks(text, width - value.byte_length())
    text += value


def _write_fixed(mut text: String, value: Float64, decimals: Int, width: Int):
    """A number with some decimals, and blanks before it up to a width."""
    var scale = 10**decimals
    if abs(value) >= 1e14:
        text.write(value)
        return
    var whole = Int(round(abs(value) * Float64(scale)))
    var digits = String(whole % scale)
    var number = String(
        "-" if value < 0 and whole > 0 else "", whole // scale, "."
    )
    for _ in range(decimals - digits.byte_length()):
        number += "0"
    number += digits
    _write_right(text, number, width)


def _hybrid(number: Int, width: Int) -> String:
    """A number of `width` characters, which goes on after all digits are 9 as
    A000 to ZZZZ, then as a000 to zzzz."""
    var text = String()
    if number < 10**width:
        _write_right(text, String(number), width)
        return text^
    var block = 26 * 36 ** (width - 1)
    var left = (number - 10**width) % (2 * block)
    var letters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if left >= block:
        letters = "0123456789abcdefghijklmnopqrstuvwxyz"
        left -= block
    left += 10 * 36 ** (width - 1)
    for i in reversed(range(width)):
        text += chr(Int(letters.as_bytes()[left // 36**i % 36]))
    return text^
