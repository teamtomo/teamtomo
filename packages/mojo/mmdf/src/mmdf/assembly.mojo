"""Biological assemblies: copies of the chains of a file, moved into place."""

from std.math import ceildiv

from max.algorithm import parallelize

from .atoms import Atoms, taken
from .names import Names
from .parts import Deposited

# images of one atom that are this close, in Angstroms, are on an axis of symmetry
comptime SAME_PLACE = 0.2
comptime ATOMS_PER_TASK = 256
# from which it is faster to sort them than to compare each with all others
comptime MANY_IMAGES = 64


struct Operator(Copyable, Movable):
    """A rotation and a translation: the rows of a 3 x 4 matrix."""

    var values: List[Float64]

    def __init__(out self, var values: List[Float64]):
        self.values = values^

    def after(self, first: Self) -> Self:
        """The operator that applies `first`, then this one."""
        var values = List[Float64]()
        for i in range(3):
            for j in range(4):
                var value = self.values[4 * i + 3] if j == 3 else Float64(0)
                for k in range(3):
                    value += self.values[4 * i + k] * first.values[4 * k + j]
                values.append(value)
        return Self(values^)

    def is_identity(self) -> Bool:
        for i in range(12):
            if self.values[i] != (1.0 if i % 5 == 0 else 0.0):
                return False
        return True


struct Generator(Copyable, Movable):
    """Chains, and the operators that each give a copy of them."""

    var names: List[String]
    var by_chain: Bool  # whether `names` are of chains, or else of subchains
    var operators: List[Operator]

    def __init__(
        out self,
        var names: List[String],
        by_chain: Bool,
        var operators: List[Operator],
    ):
        self.names = names^
        self.by_chain = by_chain
        self.operators = operators^


def parse_operators(
    expression: String, known: Dict[String, Operator]
) raises -> List[Operator]:
    """The operators of an expression such as 1,2,5 or (1-60)(61,62).

    Of several groups in parentheses, each operator of one goes with each of the
    others, and the last is applied first.
    """
    var groups = List[String]()
    var text = expression.replace(" ", "").replace("\n", "")
    if "(" in text:
        for group in text.split("("):
            var inner = group.replace(")", "")
            if inner.byte_length() > 0:
                # (1,2),(3) lists two groups: none of the files does
                groups.append(String(inner.removesuffix(",")))
    else:
        groups.append(text)
    var products = List[Operator]()
    for group in groups:
        var operators = List[Operator]()
        for item in group.split(","):
            for name in _names(String(item)):
                if name not in known:
                    raise Error(
                        "the assembly needs operator ",
                        name,
                        ", which isn't there",
                    )
                operators.append(known[name].copy())
        if len(products) == 0:
            products = operators^
            continue
        var longer = List[Operator]()
        for left in products:
            for right in operators:
                longer.append(left.after(right))
        products = longer^
    return products^


def _names(item: String) -> List[String]:
    """The names of an item: itself, or of 1-60 each number."""
    var ends = item.split("-")
    if len(ends) == 2:
        try:
            return [
                String(number)
                for number in range(atol(ends[0]), atol(ends[1]) + 1)
            ]
        except:
            pass
    return [item]


struct _Copy(Copyable, Movable):
    """Copies of some atoms by one operator, which follow each other."""

    var generator: Int
    var operator: Int
    var number: Int  # of the copy, from 1
    var model: Int
    var first: Int  # its first atom in the assembly

    def __init__(
        out self,
        generator: Int,
        operator: Int,
        number: Int,
        model: Int,
        first: Int,
    ):
        self.generator = generator
        self.operator = operator
        self.number = number
        self.model = model
        self.first = first


def assemble(
    file: Deposited, generators: List[Generator], threads: Int
) raises -> Atoms:
    """The atoms of an assembly.

    Chains keep their names unless one is there more than once: then those of the
    first copy get a 1, and so on.
    """
    ref atoms = file.atoms
    # atoms of one model follow each other
    var model_starts = List[Int]()
    for i in range(len(atoms)):
        if i == 0 or atoms.model[i] != atoms.model[i - 1]:
            model_starts.append(i)
    model_starts.append(len(atoms))

    # the rows that each generator copies, of each model
    var rows = List[List[List[Int]]]()
    for generator in generators:
        var names = (
            atoms.chain.copy() if generator.by_chain else file.subchain.copy()
        )
        var is_copied = [name in generator.names for name in names.unique]
        var by_model = List[List[Int]]()
        for m in range(len(model_starts) - 1):
            by_model.append(
                [
                    i
                    for i in range(model_starts[m], model_starts[m + 1])
                    if is_copied[Int(names.codes[i])]
                ]
            )
        rows.append(by_model^)

    var copies = List[_Copy]()
    var n = 0
    for m in range(len(model_starts) - 1):
        var number = 0
        for g in range(len(generators)):
            for o in range(len(generators[g].operators)):
                number += 1
                copies.append(_Copy(g, o, number, m, n))
                n += len(rows[g][m])
    if n == 0:
        raise Error("the assembly has none of the atoms")
    if len(copies) == len(model_starts) - 1 and (
        generators[0].operators[0].is_identity()
    ):
        if n == len(atoms):
            return atoms.copy()
        var kept = List[Int](capacity=n)
        for by_model in rows[0]:
            for row in by_model:
                kept.append(row)
        return atoms.take(kept)

    var sources = List[Int](unsafe_uninit_length=n)
    var x = List[Float64](unsafe_uninit_length=n)
    var y = List[Float64](unsafe_uninit_length=n)
    var z = List[Float64](unsafe_uninit_length=n)
    var into = sources.unsafe_ptr()
    var into_x = x.unsafe_ptr()
    var into_y = y.unsafe_ptr()
    var into_z = z.unsafe_ptr()

    def copy_atoms(
        k: Int,
    ) {
        imm atoms,
        imm copies,
        imm rows,
        imm generators,
        imm into,
        imm into_x,
        imm into_y,
        imm into_z,
    }:
        ref copy = copies[k]
        ref copied = rows[copy.generator][copy.model]
        ref operator = generators[copy.generator].operators[copy.operator]
        var moves = not operator.is_identity()
        ref m = operator.values
        for i in range(len(copied)):
            var row = copied[i]
            var at = copy.first + i
            var px = atoms.x[row]
            var py = atoms.y[row]
            var pz = atoms.z[row]
            into[unsafe_offset=at] = row
            if moves:
                into_x[unsafe_offset=at] = (
                    m[0] * px + m[1] * py + m[2] * pz + m[3]
                )
                into_y[unsafe_offset=at] = (
                    m[4] * px + m[5] * py + m[6] * pz + m[7]
                )
                into_z[unsafe_offset=at] = (
                    m[8] * px + m[9] * py + m[10] * pz + m[11]
                )
            else:
                into_x[unsafe_offset=at] = px
                into_y[unsafe_offset=at] = py
                into_z[unsafe_offset=at] = pz

    parallelize(copy_atoms, len(copies), max(1, min(threads, len(copies))))

    var assembly = atoms.take(sources)
    assembly.x = x^
    assembly.y = y^
    assembly.z = z^
    var is_merged = _merge_images(assembly, len(atoms), copies, rows, threads)
    _name_chains(assembly, copies, rows, is_merged)
    if True not in is_merged:
        return assembly^
    return assembly.take([i for i in range(len(is_merged)) if not is_merged[i]])


def _name_chains(
    mut assembly: Atoms,
    copies: List[_Copy],
    rows: List[List[List[Int]]],
    is_merged: List[Bool],
):
    """Number the chains, if one of them is there more than once.

    Atoms that are merged into others don't count.
    """
    ref codes = assembly.chain.codes
    var n_names = len(assembly.chain.unique)
    var has = List[List[Bool]]()  # which chains each copy has
    for copy in copies:
        var chains = List[Bool](length=n_names, fill=False)
        for i in range(len(rows[copy.generator][copy.model])):
            if not is_merged[copy.first + i]:
                chains[Int(codes[copy.first + i])] = True
        has.append(chains^)
    var is_repeated = False
    for name in range(n_names):
        var last_model = -1
        for k in range(len(copies)):
            if has[k][name]:
                if copies[k].model == last_model:
                    is_repeated = True
                last_model = copies[k].model
    if not is_repeated:
        return
    var names = List[String]()
    var numbered = Dict[String, Int]()
    for k in range(len(copies)):
        var renamed = List[Int32](length=n_names, fill=0)
        for name in range(n_names):
            if has[k][name]:
                var new = String(assembly.chain.unique[name], copies[k].number)
                renamed[name] = Int32(numbered.setdefault(new, len(names)))
                if Int(renamed[name]) == len(names):
                    names.append(new)
        var first = copies[k].first
        for i in range(len(rows[copies[k].generator][copies[k].model])):
            codes[first + i] = renamed[Int(codes[first + i])]
    assembly.chain.unique = names^


def _merge_images(
    mut assembly: Atoms,
    n_atoms: Int,
    copies: List[_Copy],
    rows: List[List[List[Int]]],
    threads: Int,
) -> List[Bool]:
    """Merge the images of an atom that lies on an axis of symmetry into the first.

    It is where they are on average, and has the sum of their occupancies, up to 1.
    Returns which atoms are merged into others, and should go.
    """
    # where each atom is among those that each generator copies, or -1
    var places = List[List[Int32]]()
    for by_model in rows:
        var place = List[Int32](length=n_atoms, fill=-1)
        for copied in by_model:
            for i in range(len(copied)):
                place[copied[i]] = Int32(i)
        places.append(place^)
    var model_of = List[Int32](length=n_atoms, fill=-1)
    for by_model in rows:
        for m in range(len(by_model)):
            for row in by_model[m]:
                model_of[row] = Int32(m)
    var is_merged = List[Bool](length=len(assembly), fill=False)
    var n_tasks = ceildiv(n_atoms, ATOMS_PER_TASK)
    var merged = is_merged.unsafe_ptr()
    var x = assembly.x.unsafe_ptr()
    var y = assembly.y.unsafe_ptr()
    var z = assembly.z.unsafe_ptr()
    var occupancy = assembly.occupancy.unsafe_ptr()

    def merge(
        task: Int,
    ) {
        imm copies,
        imm places,
        imm model_of,
        imm n_atoms,
        imm merged,
        imm x,
        imm y,
        imm z,
        imm occupancy,
    }:
        var images = List[Int]()
        var along_x = List[Float64]()
        for row in range(
            task * ATOMS_PER_TASK, min((task + 1) * ATOMS_PER_TASK, n_atoms)
        ):
            images.clear()
            for copy in copies:
                if copy.model != Int(model_of[row]):
                    continue
                var place = places[copy.generator][row]
                if place >= 0:
                    images.append(copy.first + Int(place))
            # few atoms have images that are close: most need no more than this
            along_x.clear()
            for image in images:
                along_x.append(x[unsafe_offset=image])
            sort(along_x)
            var is_close = False
            for i in range(1, len(along_x)):
                is_close = is_close or along_x[i] - along_x[i - 1] <= SAME_PLACE
            if not is_close:
                continue
            if len(images) > MANY_IMAGES and not _has_close_pair(
                images, x, y, z
            ):
                continue
            for i in range(len(images)):
                var first = images[i]
                if merged[unsafe_offset=first]:
                    continue
                var at = SIMD[DType.float64, 4](
                    x[unsafe_offset=first],
                    y[unsafe_offset=first],
                    z[unsafe_offset=first],
                    0,
                )
                var total = at
                var sum = occupancy[unsafe_offset=first]
                var count = 1
                for j in range(i + 1, len(images)):
                    var other = images[j]
                    var dx = x[unsafe_offset=other] - at[0]
                    if dx * dx > SAME_PLACE * SAME_PLACE:
                        continue
                    var there = SIMD[DType.float64, 4](
                        x[unsafe_offset=other],
                        y[unsafe_offset=other],
                        z[unsafe_offset=other],
                        0,
                    )
                    var apart = there - at
                    if (
                        apart * apart
                    ).reduce_add() > SAME_PLACE * SAME_PLACE or (
                        merged[unsafe_offset=other]
                    ):
                        continue
                    total += there
                    sum += occupancy[unsafe_offset=other]
                    count += 1
                    merged[unsafe_offset=other] = True
                if count > 1:
                    total /= Float64(count)
                    x[unsafe_offset=first] = total[0]
                    y[unsafe_offset=first] = total[1]
                    z[unsafe_offset=first] = total[2]
                    occupancy[unsafe_offset=first] = min(sum, 1.0)

    parallelize(merge, n_tasks, max(1, min(threads, n_tasks)))
    return is_merged^


def _has_close_pair(
    images: List[Int],
    x: Pointer[Float64, _],
    y: Pointer[Float64, _],
    z: Pointer[Float64, _],
) -> Bool:
    """Whether two images are in the same place."""
    var order = images.copy()

    def is_first(a: Int, b: Int) {imm x} -> Bool:
        return x[unsafe_offset=a] < x[unsafe_offset=b]

    sort(order, is_first)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            var dx = x[unsafe_offset=order[j]] - x[unsafe_offset=order[i]]
            if dx > SAME_PLACE:
                break
            var dy = y[unsafe_offset=order[j]] - y[unsafe_offset=order[i]]
            var dz = z[unsafe_offset=order[j]] - z[unsafe_offset=order[i]]
            if dx * dx + dy * dy + dz * dz <= SAME_PLACE * SAME_PLACE:
                return True
    return False
