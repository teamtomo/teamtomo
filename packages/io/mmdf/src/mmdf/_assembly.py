"""The first biological assembly of a structure."""

import itertools
import re

import gemmi


def first_assembly(
    structure: gemmi.Structure, document: gemmi.cif.Document
) -> gemmi.Structure:
    """Return the first biological assembly of ``structure`` (which is consumed).

    ``document`` is the mmCIF file it was read from, or empty.
    """
    if len(document) > 0:
        _correct_products(structure.assemblies[0], document[0])
    name = structure.assemblies[0].name
    # Dup keeps chain names; number them only if that leaves duplicate names
    kept_names = structure.clone()
    kept_names.transform_to_assembly(name, gemmi.HowToNameCopiedChain.Dup)
    if all(len({chain.name for chain in model}) == len(model) for model in kept_names):
        return kept_names
    structure.transform_to_assembly(name, gemmi.HowToNameCopiedChain.AddNumber)
    return structure


def _correct_products(assembly: gemmi.Assembly, block: gemmi.cif.Block) -> None:
    """Give an assembly all operators of expressions such as (1-60)(61-88).

    Each of the first group goes with each of the second, which is applied first:
    these are 1680, the capsid of PDB 1m4x. gemmi (0.7.5) has those of one group.
    """
    table = block.find("_pdbx_struct_assembly_gen.", ["assembly_id", "oper_expression"])
    expressions = [row.str(1) for row in table if row.str(0) == assembly.name]
    if not any(len(_groups(expression)) > 1 for expression in expressions):
        return
    if len(expressions) != len(assembly.generators):
        raise ValueError(f"cannot tell the operators of assembly {assembly.name}")
    transforms = _read_transforms(block)
    for generator, expression in zip(assembly.generators, expressions, strict=True):
        groups = _groups(expression)
        if len(groups) < 2:
            continue
        generator.operators.clear()
        for names in itertools.product(*groups):
            operator = gemmi.Assembly.Operator()
            operator.name = "x".join(names)
            operator.transform = transforms[names[0]]
            for name in names[1:]:
                operator.transform = operator.transform.combine(transforms[name])
            generator.operators.append(operator)


def _groups(expression: str) -> list[list[str]]:
    """The names of the operators in each pair of parentheses."""
    groups = []
    for group in re.findall(r"\(([^()]*)\)", expression):
        names: list[str] = []
        for item in "".join(group.split()).split(","):
            first, dash, last = item.partition("-")
            if dash and first.isdecimal() and last.isdecimal():
                names += map(str, range(int(first), int(last) + 1))
            else:
                names.append(item)
        groups.append(names)
    return groups


def _read_transforms(block: gemmi.cif.Block) -> dict[str, gemmi.Transform]:
    tags = ["id"]
    for i in (1, 2, 3):
        tags += [f"matrix[{i}][{j}]" for j in (1, 2, 3)] + [f"vector[{i}]"]
    transforms = {}
    for row in block.find("_pdbx_struct_oper_list.", tags):
        values = [gemmi.cif.as_number(row[i]) for i in range(1, 13)]
        transform = gemmi.Transform()
        transform.mat.fromlist([values[i : i + 3] for i in (0, 4, 8)])
        transform.vec.fromlist([values[i] for i in (3, 7, 11)])
        transforms[row.str(0)] = transform
    return transforms
