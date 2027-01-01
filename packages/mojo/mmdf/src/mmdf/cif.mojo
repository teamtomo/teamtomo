"""Atoms and assemblies of mmCIF text."""

from std.math import isnan

from max.algorithm import parallelize

from .assembly import Generator, Operator, parse_operators
from .names import BytePtr
from .parts import (
    ALTERNATE,
    ATOM,
    CHAIN,
    ELEMENT,
    ENDED,
    INSERTION,
    RESIDUE,
    SUBCHAIN,
    UNUSUAL,
    WRONG,
    Deposited,
    Part,
    join,
    split_lines,
)
from .tokens import (
    END,
    NAN,
    NL,
    PLAIN,
    Token,
    ends_values,
    is_missing,
    line_end,
    line_number,
    next_token,
    parse_float,
    parse_int,
    starts_with,
    string,
)

comptime ATOM_SITE = "_atom_site."
comptime GENERATORS = "_pdbx_struct_assembly_gen."
comptime OPERATORS = "_pdbx_struct_oper_list."

# what is read of an atom: the index of each in `_Columns.places`
comptime GROUP = 0
comptime SYMBOL = 1
comptime LABEL_ATOM = 2
comptime LABEL_ALT = 3
comptime LABEL_RESIDUE = 4
comptime LABEL_CHAIN = 5
comptime LABEL_SEQ = 6
comptime INS_CODE = 7
comptime X = 8
comptime Y = 9
comptime Z = 10
comptime OCCUPANCY = 11
comptime B_ISO = 12
comptime FORMAL_CHARGE = 13
comptime AUTH_SEQ = 14
comptime AUTH_RESIDUE = 15
comptime AUTH_CHAIN = 16
comptime AUTH_ATOM = 17
comptime MODEL = 18
comptime TAGS = (
    "group_pdb type_symbol label_atom_id label_alt_id label_comp_id"
    " label_asym_id label_seq_id pdbx_pdb_ins_code cartn_x cartn_y cartn_z"
    " occupancy b_iso_or_equiv pdbx_formal_charge auth_seq_id auth_comp_id"
    " auth_asym_id auth_atom_id pdbx_pdb_model_num"
)


struct _Columns(Copyable, Movable):
    """Which value of a row is what."""

    var places: List[Int]  # -1 for what the file doesn't have
    var n: Int

    def __init__(out self, tags: List[String]) raises:
        self.places = List[Int]()
        self.n = len(tags)
        for wanted in String(TAGS).split():
            var place = -1
            for i in range(len(tags)):
                if tags[i] == wanted:
                    place = i
                    break
            self.places.append(place)
        for needed in [SYMBOL, X, Y, Z]:
            if self.places[needed] < 0:
                raise Error(
                    "the atoms have no ",
                    String(TAGS).split()[needed],
                    " column",
                )
        for pair in [
            (LABEL_ATOM, AUTH_ATOM),
            (LABEL_RESIDUE, AUTH_RESIDUE),
            (LABEL_CHAIN, AUTH_CHAIN),
            (LABEL_SEQ, AUTH_SEQ),
        ]:
            if self.places[pair[0]] < 0 and self.places[pair[1]] < 0:
                raise Error(
                    "the atoms have no ",
                    String(TAGS).split()[pair[0]],
                    " column",
                )


def read_cif(
    text: BytePtr, size: Int, threads: Int
) raises -> Tuple[Deposited, List[Generator]]:
    """The atoms, and what the first assembly is made of."""
    var starts = _find_categories(text, size, threads)
    if starts[0] < 0:
        raise Error("there are no atoms: is it an mmCIF file?")
    var atoms = _read_atoms(text, size, starts[0], threads)
    if len(atoms.atoms) == 0:
        raise Error("there are no atoms in the file's table of them")
    var generators = List[Generator]()
    if starts[1] >= 0 and starts[2] >= 0:
        var table = _Table(text, size, starts[1], GENERATORS)
        var operators = _read_operators(
            _Table(text, size, starts[2], OPERATORS)
        )
        var name = table.column("assembly_id")
        var expression = table.column("oper_expression")
        var subchains = table.column("asym_id_list")
        for row in table.rows:
            if row[name] != table.rows[0][name]:
                continue
            var names = [
                String(part.strip()) for part in row[subchains].split(",")
            ]
            generators.append(
                Generator(
                    names^, False, parse_operators(row[expression], operators)
                )
            )
    return atoms^, generators^


def _find_categories(
    text: BytePtr, size: Int, threads: Int
) -> Tuple[Int, Int, Int]:
    """Where the first names of atoms, generators and operators are, or -1."""
    var cuts = split_lines(text, 0, size, threads)
    var n = len(cuts) - 1
    var found = List[Int](length=3 * n, fill=-1)
    var into = found.unsafe_ptr()

    def find(k: Int) {imm text, imm cuts, imm into}:
        var at = cuts[k]
        var stop = cuts[k + 1]
        while at < stop:
            var start = at
            while start < stop and (
                text[unsafe_offset=start] == 32
                or text[unsafe_offset=start] == 9
            ):
                start += 1
            if starts_with(text, start, stop, "loop_ "):
                start += 6
                while start < stop and text[unsafe_offset=start] == 32:
                    start += 1
            if text[unsafe_offset=start] == 95:  # _
                if into[unsafe_offset=3 * k] < 0 and starts_with(
                    text, start, stop, ATOM_SITE
                ):
                    into[unsafe_offset=3 * k] = start
                elif into[unsafe_offset=3 * k + 1] < 0 and starts_with(
                    text, start, stop, GENERATORS
                ):
                    into[unsafe_offset=3 * k + 1] = start
                elif into[unsafe_offset=3 * k + 2] < 0 and starts_with(
                    text, start, stop, OPERATORS
                ):
                    into[unsafe_offset=3 * k + 2] = start
            at = line_end(text, at, stop) + 1

    if n > 1:
        parallelize(find, n, min(threads, n))
    else:
        find(0)
    var firsts = (-1, -1, -1)
    for k in reversed(range(n)):
        if found[3 * k] >= 0:
            firsts[0] = found[3 * k]
        if found[3 * k + 1] >= 0:
            firsts[1] = found[3 * k + 1]
        if found[3 * k + 2] >= 0:
            firsts[2] = found[3 * k + 2]
    return firsts


# ---------------------------------------------------------------------------
# atoms
# ---------------------------------------------------------------------------


def _read_atoms(
    text: BytePtr, size: Int, start: Int, threads: Int
) raises -> Deposited:
    var tags = List[String]()
    var at = start
    while True:
        var before = at
        var token = next_token(text, at, size)
        if token.kind != PLAIN or text[unsafe_offset=token.start] != 95:
            at = before
            break
        if not starts_with(text, token.start, token.stop, ATOM_SITE):
            raise Error("the names of the atoms' columns are mixed with others")
        tags.append(
            String(
                string(
                    text, token.start + ATOM_SITE.byte_length(), token.stop
                ).lower()
            )
        )
    var columns = _Columns(tags)
    var parts: List[Part]
    # mostly each atom has a line, so that threads can start at any line
    at = (
        line_end(text, at, size) + 1 if text[unsafe_offset=at] == NL
        or _is_blank_line(text, at, size) else at
    )
    var cuts = split_lines(text, min(at, size), size, threads)
    var n = len(cuts) - 1
    parts = List[Part](length=n, fill=Part())
    var into = parts.unsafe_ptr()

    def read_part(k: Int) {imm text, imm size, imm cuts, imm columns, imm into}:
        into[unsafe_offset=k] = _read_rows[True](
            text, size, cuts[k], cuts[k + 1], columns
        )

    if n > 1:
        parallelize(read_part, n, min(threads, n))
    else:
        read_part(0)
    for k in range(n):
        if parts[k].status >= UNUSUAL:
            parts = [_read_rows[False](text, size, at, size, columns)]
            if parts[0].status == WRONG:
                raise Error(
                    "line ",
                    line_number(text, parts[0].at),
                    ": ",
                    parts[0].problem,
                )
            break
        if parts[k].status == ENDED:
            parts.shrink(k + 1)
            break
    return join(parts, threads)


def _is_blank_line(text: BytePtr, start: Int, size: Int) -> Bool:
    var at = start
    while at < size and text[unsafe_offset=at] != NL:
        if text[unsafe_offset=at] > 32:
            return False
        at += 1
    return True


def _read_rows[
    line_by_line: Bool
](text: BytePtr, size: Int, start: Int, stop: Int, columns: _Columns) -> Part:
    """The atoms of the rows that start from `start` to `stop`.

    With `line_by_line`, each has to have a line of its own.
    """
    var part = Part(capacity=(stop - start) // 70 + 16)
    var tokens = List[Token](length=columns.n, fill=Token(0, 0, PLAIN))
    var at = start
    while True:
        var token = next_token(text, at, size)
        if token.start >= stop and token.kind != END:
            return part^
        if ends_values(text, token):
            part.status = ENDED
            return part^
        tokens[0] = token
        for c in range(1, columns.n):
            tokens[c] = next_token(text, at, size)
            if ends_values(text, tokens[c]):
                part.stop(WRONG, token.start, "the atom has too few values")
                return part^
        comptime if line_by_line:
            if line_end(text, token.start, size) < tokens[
                columns.n - 1
            ].stop or (not _is_blank_line(text, at, size)):
                part.stop(UNUSUAL, token.start)
                return part^
        if not _add_atom(text, tokens, columns, part):
            return part^


@always_inline
def _value(
    text: BytePtr, tokens: List[Token], columns: _Columns, what: Int
) -> Token:
    """What a row has of something, or no text if it isn't given."""
    var place = columns.places[what]
    if place < 0 or is_missing(text, tokens[place]):
        return Token(0, 0, END)
    return tokens[place]


@always_inline
def _either(
    text: BytePtr,
    tokens: List[Token],
    columns: _Columns,
    what: Int,
    otherwise: Int,
) -> Token:
    var token = _value(text, tokens, columns, what)
    if token.kind == END:
        return _value(text, tokens, columns, otherwise)
    return token


def _add_atom(
    text: BytePtr, tokens: List[Token], columns: _Columns, mut part: Part
) -> Bool:
    """Add the atom of a row; False if it can't be read."""
    var row = tokens[0].start
    var model = _value(text, tokens, columns, MODEL)
    var number = Int64(1)
    if model.kind != END and not parse_int(
        text, model.start, model.stop, number
    ):
        part.stop(WRONG, row, "the atom's model is not a number")
        return False

    var residue_id = _either(text, tokens, columns, AUTH_SEQ, LABEL_SEQ)
    var insertion = _value(text, tokens, columns, INS_CODE)
    var id = Int64(0)
    if residue_id.kind != END and not parse_int(
        text, residue_id.start, residue_id.stop, id
    ):
        # some programs write 52A there
        var last = residue_id.stop - 1
        if not parse_int(text, residue_id.start, last, id):
            part.stop(WRONG, row, "the residue's number is not one")
            return False
        insertion = Token(last, residue_id.stop, PLAIN)

    var numbers = SIMD[DType.float64, 4](0)
    for i in range(3):
        var token = tokens[columns.places[X + i]]
        var value = Float64(0)
        if is_missing(text, token):
            value = NAN
        elif not parse_float(text, token.start, token.stop, value):
            part.stop(WRONG, row, "the atom's position is not a number")
            return False
        numbers[i] = value
    var occupancy = Float64(1)
    var b_isotropic = Float64(20)
    var charge = Int64(0)
    var token = _value(text, tokens, columns, OCCUPANCY)
    if token.kind != END and not parse_float(
        text, token.start, token.stop, occupancy
    ):
        part.stop(WRONG, row, "the atom's occupancy is not a number")
        return False
    token = _value(text, tokens, columns, B_ISO)
    if token.kind != END and not parse_float(
        text, token.start, token.stop, b_isotropic
    ):
        part.stop(WRONG, row, "the atom's B factor is not a number")
        return False
    token = _value(text, tokens, columns, FORMAL_CHARGE)
    if token.kind != END and not parse_int(
        text, token.start, token.stop, charge
    ):
        part.stop(WRONG, row, "the atom's charge is not an integer")
        return False

    var group = _value(text, tokens, columns, GROUP)
    part.is_heteroatom.append(
        group.kind != END and text[unsafe_offset=group.start] | 32 == 104  # h
    )
    part.model.append(number)
    part.residue_id.append(id)
    part.x.append(numbers[0])
    part.y.append(numbers[1])
    part.z.append(numbers[2])
    part.occupancy.append(occupancy)
    part.b_isotropic.append(b_isotropic)
    part.charge.append(charge)
    part.add_text(INSERTION, text, insertion.start, insertion.stop)
    token = _either(text, tokens, columns, AUTH_CHAIN, LABEL_CHAIN)
    part.add_text(CHAIN, text, token.start, token.stop)
    token = _either(text, tokens, columns, AUTH_RESIDUE, LABEL_RESIDUE)
    part.add_text(RESIDUE, text, token.start, token.stop)
    token = _either(text, tokens, columns, AUTH_ATOM, LABEL_ATOM)
    part.add_text(ATOM, text, token.start, token.stop)
    token = _value(text, tokens, columns, LABEL_ALT)
    part.add_text(ALTERNATE, text, token.start, token.stop)
    token = _value(text, tokens, columns, SYMBOL)
    part.add_text(ELEMENT, text, token.start, token.stop)
    token = _value(text, tokens, columns, LABEL_CHAIN)
    part.add_text(SUBCHAIN, text, token.start, token.stop)
    return True


# ---------------------------------------------------------------------------
# assemblies
# ---------------------------------------------------------------------------


struct _Table(Movable):
    """A small category of a file, as text."""

    var name: String
    var tags: List[String]
    var rows: List[List[String]]

    def __init__(
        out self, text: BytePtr, size: Int, start: Int, name: String
    ) raises:
        self.name = name
        self.tags = List[String]()
        self.rows = List[List[String]]()
        var at = start
        var values = List[String]()
        var is_loop = True
        while True:
            var token = next_token(text, at, size)
            if ends_values(text, token):
                if token.kind == END or not starts_with(
                    text, token.start, token.stop, name
                ):
                    break
                # a name after a value: each has one value, after it
                is_loop = is_loop and len(values) == 0
                self.tags.append(
                    String(
                        string(
                            text, token.start + name.byte_length(), token.stop
                        ).lower()
                    )
                )
            else:
                values.append(string(text, token.start, token.stop))
        if len(values) % len(self.tags) != 0 or (
            not is_loop and len(values) != len(self.tags)
        ):
            raise Error("the values of ", name, " don't match its names")
        for first in range(0, len(values), len(self.tags)):
            self.rows.append([values[first + i] for i in range(len(self.tags))])

    def column(self, tag: String) raises -> Int:
        for i in range(len(self.tags)):
            if self.tags[i] == tag:
                return i
        raise Error("there is no ", self.name, tag)


def _read_operators(table: _Table) raises -> Dict[String, Operator]:
    var operators = Dict[String, Operator]()
    var id = table.column("id")
    var places = List[Int]()
    for i in range(1, 4):
        for j in range(1, 4):
            places.append(table.column(String("matrix[", i, "][", j, "]")))
        places.append(table.column(String("vector[", i, "]")))
    for row in table.rows:
        operators[row[id]] = Operator([atof(row[place]) for place in places])
    return operators^
