"""Atoms and assemblies of the text of PDB files."""

from max.algorithm import parallelize

from .assembly import Generator, Operator
from .elements import find_element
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
    WRONG,
    Deposited,
    Part,
    join,
    split_lines,
)
from .tokens import (
    line_end,
    line_number,
    parse_float,
    parse_int,
    starts_with,
    string,
)

comptime SAME_MODEL = Int64.min  # that of the atoms before a part


def read_pdb(
    text: BytePtr, size: Int, threads: Int
) raises -> Tuple[Deposited, List[Generator]]:
    """The atoms, and what the first assembly is made of."""
    var cuts = split_lines(text, 0, size, threads)
    var n = len(cuts) - 1
    var parts = List[Part](length=n, fill=Part())
    var into = parts.unsafe_ptr()

    def read_part(k: Int) {imm text, imm cuts, imm into}:
        into[unsafe_offset=k] = _read_lines(text, cuts[k], cuts[k + 1])

    if n > 1:
        parallelize(read_part, n, min(threads, n))
    else:
        read_part(0)
    var model = Int64(1)
    for k in range(n):
        ref part = parts[k]
        if part.status == WRONG:
            raise Error("line ", line_number(text, part.at), ": ", part.problem)
        for ref number in part.model:
            if number != SAME_MODEL:
                break
            number = model
        if part.at != 0:  # the last model that starts in the part
            model = Int64(part.at - 1)
        if part.status == ENDED:
            parts.shrink(k + 1)
            break
    var atoms = join(parts, threads)
    if len(atoms.atoms) == 0:
        raise Error("there are no atoms: is it a PDB file?")
    return atoms^, _read_assembly(text, size)


def _read_lines(text: BytePtr, start: Int, stop: Int) -> Part:
    """The atoms of some lines. `Part.at` is the number of the last model that
    starts there, plus 1, or 0 if none does."""
    var part = Part(capacity=(stop - start) // 80 + 16)
    var model = SAME_MODEL
    var at = start
    while at < stop:
        var line = at
        var end = line_end(text, at, stop)
        at = end + 1
        while end > line and text[unsafe_offset=end - 1] <= 32:
            end -= 1
        if starts_with(text, line, end, "atom") or starts_with(
            text, line, end, "hetatm"
        ):
            if not _add_atom(text, line, end, model, part):
                return part^
        elif starts_with(text, line, end, "model "):
            var number = Int64(0)
            var field = _field(text, line, end, 6, 20)
            if not parse_int(text, field[0], field[1], number):
                part.stop(WRONG, line, "the model's number is not one")
                return part^
            model = number
            part.at = Int(number) + 1
        elif end - line == 3 and starts_with(text, line, end, "end"):
            part.status = ENDED
            return part^
    return part^


@always_inline
def _field(
    text: BytePtr, line: Int, end: Int, first: Int, last: Int
) -> Tuple[Int, Int]:
    """Where the text of columns `first` to `last`, from 0, starts and ends, without
    the blanks around it."""
    var start = min(line + first, end)
    var stop = min(line + last, end)
    while start < stop and text[unsafe_offset=start] <= 32:
        start += 1
    while stop > start and text[unsafe_offset=stop - 1] <= 32:
        stop -= 1
    return start, stop


def _add_atom(
    text: BytePtr, line: Int, end: Int, model: Int64, mut part: Part
) -> Bool:
    """Add the atom of a line; False if it can't be read."""
    if end - line < 54:
        part.stop(WRONG, line, "the line of the atom is too short")
        return False
    var numbers = SIMD[DType.float64, 4](0)
    for i in range(3):
        var field = _field(text, line, end, 30 + 8 * i, 38 + 8 * i)
        var value = Float64(0)
        if not parse_float(text, field[0], field[1], value):
            part.stop(WRONG, line, "the atom's position is not a number")
            return False
        numbers[i] = value
    # a file that leaves these out ends its lines before them
    var occupancy = Float64(1)
    if end - line > 54:
        var field = _field(text, line, end, 54, 60)
        occupancy = 0
        if field[0] < field[1] and not parse_float(
            text, field[0], field[1], occupancy
        ):
            part.stop(WRONG, line, "the atom's occupancy is not a number")
            return False
    var b_isotropic = Float64(20)
    if end - line > 60:
        var field = _field(text, line, end, 60, 66)
        b_isotropic = 0
        if field[0] < field[1] and not parse_float(
            text, field[0], field[1], b_isotropic
        ):
            part.stop(WRONG, line, "the atom's B factor is not a number")
            return False
    var id = Int64(0)
    var field = _field(text, line, end, 22, 26)
    if not _parse_hybrid(text, field[0], field[1], id):
        part.stop(WRONG, line, "the residue's number is not one")
        return False

    part.model.append(model)
    part.is_heteroatom.append(text[unsafe_offset=line] | 32 == 104)  # h
    part.residue_id.append(id)
    part.x.append(numbers[0])
    part.y.append(numbers[1])
    part.z.append(numbers[2])
    part.occupancy.append(occupancy)
    part.b_isotropic.append(b_isotropic)
    part.charge.append(_charge(text, line, end))
    field = _field(text, line, end, 20, 22)
    part.add_text(CHAIN, text, field[0], field[1])
    part.add_text(SUBCHAIN, text, 0, 0)
    field = _field(text, line, end, 17, 20)
    part.add_text(RESIDUE, text, field[0], field[1])
    field = _field(text, line, end, 26, 27)
    part.add_text(INSERTION, text, field[0], field[1])
    field = _field(text, line, end, 12, 16)
    part.add_text(ATOM, text, field[0], field[1])
    field = _field(text, line, end, 16, 17)
    part.add_text(ALTERNATE, text, field[0], field[1])
    field = _field(text, line, end, 76, 78)
    if field[0] == field[1]:
        field = _element(text, line, end)
    part.add_text(ELEMENT, text, field[0], field[1])
    return True


def _element(text: BytePtr, line: Int, end: Int) -> Tuple[Int, Int]:
    """Where an element's symbol is in the name of an atom, of a file without them.

    Names start in the second of their four columns, unless the symbol has two
    letters, or the name four characters.
    """
    var start = line + 12
    var first = text[unsafe_offset=start] | 32
    if first < 97 or first > 122:  # a blank, or the number of a hydrogen
        return start + 1, start + 2
    if text[unsafe_offset=start + 3] > 32 and first == 104:  # HG21
        return start, start + 1
    if text[unsafe_offset=start + 1] > 32:
        if find_element(string(text, start, start + 2)).atomic_number > 0:
            return start, start + 2
    return start, start + 1


def _charge(text: BytePtr, line: Int, end: Int) -> Int64:
    """A charge such as 2+, or +2 as some programs write it."""
    if end - line < 79:
        return 0
    var digit = text[unsafe_offset=line + 78]
    var sign = text[unsafe_offset=line + 79] if end - line > 79 else UInt8(32)
    if digit == 43 or digit == 45:
        digit, sign = sign, digit
    if digit < 48 or digit > 57:
        return 0
    return -Int64(digit - 48) if sign == 45 else Int64(digit - 48)


def _parse_hybrid(
    text: BytePtr, start: Int, stop: Int, mut value: Int64
) -> Bool:
    """A number that goes on from 9999 as A000 to ZZZZ, then a000 to zzzz."""
    if start == stop:
        return False
    var first = text[unsafe_offset=start]
    if first < 65:
        return parse_int(text, start, stop, value)
    var is_lower = first >= 97
    var number = Int64(0)
    for at in range(start, stop):
        var byte = text[unsafe_offset=at]
        var digit: UInt8
        if byte >= 48 and byte <= 57:
            digit = byte - 48
        elif is_lower and byte >= 97 and byte <= 122:
            digit = byte - 87
        elif not is_lower and byte >= 65 and byte <= 90:
            digit = byte - 55
        else:
            return False
        number = number * 36 + Int64(digit)
    var n = stop - start
    var block = 36 ** (n - 1)
    value = number - Int64(10 * block) + Int64(10**n)
    if is_lower:
        value += Int64(26 * block)
    return True


def _read_assembly(text: BytePtr, size: Int) raises -> List[Generator]:
    """The first biological assembly that remark 350 describes."""
    var generators = List[Generator]()
    var n_assemblies = 0
    var values = List[Float64]()
    var at = 0
    while at < size:
        var line = at
        var end = line_end(text, at, size)
        at = end + 1
        if starts_with(text, line, end, "atom") or starts_with(
            text, line, end, "model "
        ):
            break
        if not starts_with(text, line, end, "remark 350"):
            continue
        var remark = string(text, line + 10, end)
        if "BIOMOLECULE:" in remark:
            n_assemblies += 1
            if n_assemblies > 1:
                break
        elif "CHAINS:" in remark:
            var names = List[String]()
            for name in remark.split("CHAINS:")[1].split(","):
                if name.strip().byte_length() > 0:
                    names.append(String(name.strip()))
            if "APPLY" in remark:
                generators.append(Generator(names^, True, List[Operator]()))
            elif len(generators) > 0:
                for name in names:
                    generators[len(generators) - 1].names.append(name)
        elif "BIOMT" in remark and len(generators) > 0:
            var fields = remark.split()
            if len(fields) != 6:
                raise Error(
                    "line ", line_number(text, line), ": not a transformation"
                )
            if fields[0] == "BIOMT1":
                values = List[Float64]()
            for i in range(2, 6):
                values.append(atof(fields[i]))
            if fields[0] == "BIOMT3" and len(values) == 12:
                generators[len(generators) - 1].operators.append(
                    Operator(values.copy())
                )
    return generators^
