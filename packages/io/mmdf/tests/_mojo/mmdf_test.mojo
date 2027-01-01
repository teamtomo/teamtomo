"""The Mojo package `mmdf`, for the Python tests to compare with gemmi."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from mmdf import Atoms, Names, read, write


def _list[dtype: DType](values: List[Scalar[dtype]]) raises -> PythonObject:
    var items = Python.list()
    for value in values:
        items.append(value)
    return items


def _list(values: List[Bool]) raises -> PythonObject:
    var items = Python.list()
    for value in values:
        items.append(value)
    return items


def _list(values: List[String]) raises -> PythonObject:
    var items = Python.list()
    for value in values:
        items.append(value)
    return items


def _names(names: Names) raises -> PythonObject:
    return Python.tuple(_list(names.unique), _list(names.codes))


def read_columns(
    path: PythonObject, assembly: PythonObject
) raises -> PythonObject:
    """The columns of `Atoms`; of text, (different strings, which each row has).
    """
    var atoms = read(String(py=path), assembly=Bool(py=assembly))
    var columns = Python.dict()
    columns["model"] = _list(atoms.model)
    columns["chain"] = _names(atoms.chain)
    columns["residue"] = _names(atoms.residue)
    columns["residue_id"] = _list(atoms.residue_id)
    columns["insertion_code"] = _names(atoms.insertion_code)
    columns["atom"] = _names(atoms.atom)
    columns["alternate"] = _names(atoms.alternate)
    columns["element"] = _names(atoms.element)
    columns["is_heteroatom"] = _list(atoms.is_heteroatom)
    columns["x"] = _list(atoms.x)
    columns["y"] = _list(atoms.y)
    columns["z"] = _list(atoms.z)
    columns["charge"] = _list(atoms.charge)
    columns["occupancy"] = _list(atoms.occupancy)
    columns["b_isotropic"] = _list(atoms.b_isotropic)
    return columns


def rewrite(
    source: PythonObject, target: PythonObject, assembly: PythonObject
) raises -> PythonObject:
    """Write what is read from one file to another."""
    write(
        String(py=target),
        read(String(py=source), assembly=Bool(py=assembly)),
    )
    return PythonObject(None)


@export
def PyInit_mmdf_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mmdf_test")
        m.def_function[read_columns]("read_columns")
        m.def_function[rewrite]("rewrite")
        return m.finalize()
    except e:
        abort(String("failed to create mmdf_test module: ", e))
