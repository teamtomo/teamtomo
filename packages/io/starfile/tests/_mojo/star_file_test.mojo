"""`StarFile` of the Mojo package, for the Python tests to compare with pandas."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from starfile import Column, StarFile


def _values(column: Column) raises -> PythonObject:
    var values = Python.list()
    if column.is_int():
        for value in column.ints():
            values.append(value)
    elif column.is_float():
        for value in column.floats():
            values.append(value)
    else:
        for value in column.strings():
            values.append(value)
    return values


def read(path: PythonObject) raises -> PythonObject:
    """[(block name, is it a loop, [(column name, type, values)])]."""
    var star = StarFile(String(py=path))
    var blocks = Python.list()
    for block in star.blocks:
        var columns = Python.list()
        for column in block.columns:
            columns.append(
                Python.tuple(column.name, column.kind(), _values(column))
            )
        blocks.append(Python.tuple(block.name, block.is_loop, columns))
    return blocks


def rewrite(source: PythonObject, target: PythonObject) raises -> PythonObject:
    """Write what is read from one file to another."""
    StarFile(String(py=source)).write(String(py=target))
    return PythonObject(None)


@export
def PyInit_star_file_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("star_file_test")
        m.def_function[read]("read")
        m.def_function[rewrite]("rewrite")
        return m.finalize()
    except e:
        abort(String("failed to create star_file_test module: ", e))
