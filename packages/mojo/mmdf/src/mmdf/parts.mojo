"""Atoms that several threads read, put together and in order."""

from std.math import ceildiv

from max.algorithm import parallelize

from .atoms import Atoms, taken
from .elements import find_element
from .names import BytePtr, Coder, Names

comptime READ = 0  # all rows that the part has to read
comptime ENDED = 1  # the atoms end within the part
comptime UNUSUAL = 2  # rows that can't be read a line at a time
comptime WRONG = 3  # a row that can't be read

# the columns of text
comptime CHAIN = 0
comptime RESIDUE = 1
comptime INSERTION = 2
comptime ATOM = 3
comptime ALTERNATE = 4
comptime ELEMENT = 5
comptime SUBCHAIN = 6
comptime N_TEXTS = 7


struct Part(Copyable, Movable, Sized):
    """Atoms of some lines of a file, in their order."""

    var status: Int
    var at: Int  # the row that is unusual or wrong
    var problem: String
    var model: List[Int64]
    var residue_id: List[Int64]
    var is_heteroatom: List[Bool]
    var x: List[Float64]
    var y: List[Float64]
    var z: List[Float64]
    var charge: List[Int64]
    var occupancy: List[Float64]
    var b_isotropic: List[Float64]
    var codes: List[List[Int32]]
    var coders: List[Coder]

    def __init__(out self, capacity: Int = 0):
        self.status = READ
        self.at = 0
        self.problem = String()
        self.model = List[Int64](capacity=capacity)
        self.residue_id = List[Int64](capacity=capacity)
        self.is_heteroatom = List[Bool](capacity=capacity)
        self.x = List[Float64](capacity=capacity)
        self.y = List[Float64](capacity=capacity)
        self.z = List[Float64](capacity=capacity)
        self.charge = List[Int64](capacity=capacity)
        self.occupancy = List[Float64](capacity=capacity)
        self.b_isotropic = List[Float64](capacity=capacity)
        self.codes = List[List[Int32]]()
        self.coders = List[Coder]()
        for _ in range(N_TEXTS):
            self.codes.append(List[Int32](capacity=capacity))
            self.coders.append(Coder())

    def __len__(self) -> Int:
        return len(self.x)

    @always_inline
    def add_text(mut self, column: Int, text: BytePtr, start: Int, stop: Int):
        self.codes[column].append(
            self.coders[column].code(
                text.unsafe_offset(start), max(0, stop - start)
            )
        )

    def stop(mut self, status: Int, at: Int, var problem: String = ""):
        self.status = status
        self.at = at
        self.problem = problem^


struct Deposited(Movable):
    """The atoms of a file, and which of them an assembly of it has."""

    var atoms: Atoms
    var subchain: Names  # the label_asym_id, in mmCIF files

    def __init__(out self, var atoms: Atoms, var subchain: Names):
        self.atoms = atoms^
        self.subchain = subchain^


def join(parts: List[Part], threads: Int) -> Deposited:
    """The atoms of all parts, one after the other."""
    var firsts = List[Int]()
    var n = 0
    for part in parts:
        firsts.append(n)
        n += len(part)
    var atoms = Atoms(unsafe_uninit_length=n)
    var texts = List[Names]()
    var renamed = List[List[List[Int32]]]()  # [column][part][code in the part]
    for column in range(N_TEXTS):
        var coder = Coder()
        var codes = List[List[Int32]]()
        for part in parts:
            codes.append(
                [
                    coder.code(
                        _element(name) if column == ELEMENT else name.copy()
                    )
                    for name in part.coders[column].unique
                ]
            )
        var names = Names()
        names.unique = coder.unique.copy()
        names.codes = List[Int32](unsafe_uninit_length=n)
        texts.append(names^)
        renamed.append(codes^)

    var model = atoms.model.unsafe_ptr()
    var residue_id = atoms.residue_id.unsafe_ptr()
    var is_heteroatom = atoms.is_heteroatom.unsafe_ptr()
    var x = atoms.x.unsafe_ptr()
    var y = atoms.y.unsafe_ptr()
    var z = atoms.z.unsafe_ptr()
    var charge = atoms.charge.unsafe_ptr()
    var occupancy = atoms.occupancy.unsafe_ptr()
    var b_isotropic = atoms.b_isotropic.unsafe_ptr()
    var codes = List[Pointer[Int32, UntrackedOrigin[mut=True]]]()
    for ref names in texts:
        codes.append(
            Pointer[Int32, UntrackedOrigin[mut=True]](
                unsafe_from_address=Int(names.codes.unsafe_ptr())
            )
        )

    def copy_part(
        k: Int,
    ) {
        imm parts,
        imm firsts,
        imm renamed,
        imm model,
        imm residue_id,
        imm is_heteroatom,
        imm x,
        imm y,
        imm z,
        imm charge,
        imm occupancy,
        imm b_isotropic,
        imm codes,
    }:
        ref part = parts[k]
        var first = firsts[k]
        for i in range(len(part)):
            model[unsafe_offset=first + i] = part.model[i]
            residue_id[unsafe_offset=first + i] = part.residue_id[i]
            is_heteroatom[unsafe_offset=first + i] = part.is_heteroatom[i]
            x[unsafe_offset=first + i] = part.x[i]
            y[unsafe_offset=first + i] = part.y[i]
            z[unsafe_offset=first + i] = part.z[i]
            charge[unsafe_offset=first + i] = part.charge[i]
            occupancy[unsafe_offset=first + i] = part.occupancy[i]
            b_isotropic[unsafe_offset=first + i] = part.b_isotropic[i]
        for column in range(N_TEXTS):
            for i in range(len(part)):
                codes[column][unsafe_offset=first + i] = renamed[column][k][
                    Int(part.codes[column][i])
                ]

    if len(parts) > 1 and threads > 1:
        parallelize(copy_part, len(parts), min(threads, len(parts)))
    else:
        for k in range(len(parts)):
            copy_part(k)
    atoms.chain = texts[CHAIN].copy()
    atoms.residue = texts[RESIDUE].copy()
    atoms.insertion_code = texts[INSERTION].copy()
    atoms.atom = texts[ATOM].copy()
    atoms.alternate = texts[ALTERNATE].copy()
    atoms.element = texts[ELEMENT].copy()
    return Deposited(atoms^, texts[SUBCHAIN].copy())


def _element(symbol: String) -> String:
    """A symbol as it is written properly: Fe for FE. Some are followed by a
    charge."""
    var letters = String()
    for byte in symbol.as_bytes():
        if not (65 <= Int(byte) <= 90 or 97 <= Int(byte) <= 122):
            break
        letters += chr(Int(byte))
    return find_element(letters).symbol


def put_in_order(mut file: Deposited):
    """Put atoms of one model, chain and residue together, where the first is.

    Files have the water of each chain after all of the chains, for example. Of a
    chain that is in several places, residues of different places are different.
    """
    ref atoms = file.atoms
    var n = len(atoms)
    # runs of atoms of one residue, and the rank of each among the models, the
    # chains and the residues
    var starts = List[Int]()
    var ranks = List[SIMD[DType.int64, 4]]()
    var models = Dict[Int, Int]()
    var chains = Dict[Int, Int]()
    var residues = Dict[String, Int]()
    var is_ordered = True
    var n_places = 0
    for i in range(n):
        var is_new_chain = (
            i == 0
            or atoms.model[i] != atoms.model[i - 1]
            or atoms.chain.codes[i] != atoms.chain.codes[i - 1]
        )
        if not is_new_chain and (
            atoms.residue_id[i] == atoms.residue_id[i - 1]
            and atoms.residue.codes[i] == atoms.residue.codes[i - 1]
            and atoms.insertion_code.codes[i]
            == atoms.insertion_code.codes[i - 1]
        ):
            continue
        var model = models.setdefault(Int(atoms.model[i]), len(models))
        var chain = chains.setdefault(
            model << 32 | Int(atoms.chain.codes[i]), len(chains)
        )
        if is_new_chain:
            n_places += 1
            residues = Dict[String, Int]()
        var key = String(
            atoms.residue_id[i],
            " ",
            atoms.residue.codes[i],
            " ",
            atoms.insertion_code.codes[i],
        )
        var residue = residues.setdefault(key, len(residues))
        var rank = SIMD[DType.int64, 4](
            Int64(model), Int64(chain), Int64(n_places), Int64(residue)
        )
        if len(ranks) > 0 and not _is_before(ranks[len(ranks) - 1], rank):
            is_ordered = False
        starts.append(i)
        ranks.append(rank)
    if is_ordered:
        return
    var order = [i for i in range(len(starts))]

    def is_first(a: Int, b: Int) {imm ranks} -> Bool:
        if (ranks[a].eq(ranks[b])).reduce_and():
            return a < b
        return _is_before(ranks[a], ranks[b])

    sort(order, is_first)
    var rows = List[Int](capacity=n)
    for run in order:
        var stop = starts[run + 1] if run + 1 < len(starts) else n
        for i in range(starts[run], stop):
            rows.append(i)
    file.atoms = file.atoms.take(rows)
    file.subchain = taken(file.subchain, rows)


def _is_before(a: SIMD[DType.int64, 4], b: SIMD[DType.int64, 4]) -> Bool:
    """Whether the first numbers that differ are smaller."""
    for i in range(4):
        if a[i] != b[i]:
            return a[i] < b[i]
    return False


def split_lines(
    text: BytePtr, start: Int, stop: Int, threads: Int
) -> List[Int]:
    """Where to cut text into parts of whole lines for the threads."""
    from .tokens import line_end

    var n = max(1, min(8 * threads, (stop - start) // (256 * 1024)))
    if threads == 1:
        n = 1
    var cuts: List[Int] = [start]
    for k in range(1, n):
        var cut = line_end(text, start + (stop - start) * k // n, stop) + 1
        if cut > cuts[len(cuts) - 1] and cut < stop:
            cuts.append(cut)
    cuts.append(stop)
    return cuts^
