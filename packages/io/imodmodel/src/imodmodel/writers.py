"""Writers for the IMOD binary model file format."""

from collections.abc import Sequence
from struct import Struct, calcsize
from typing import Any, BinaryIO

import numpy as np

from .binary_specification import ModFileSpecification
from .models import (
    ID,
    IMAT,
    MINX,
    SLAN,
    Contour,
    ContourHeader,
    GeneralStorage,
    ImodModel,
    IntFlagModel,
    Mesh,
    MeshHeader,
    ModelHeader,
    Object,
    ObjectHeader,
)


def _write_to_format_str(
    file: BinaryIO, format_str: str, data: Sequence[Any] | np.ndarray
) -> None:
    # Convert data to bytes
    values: list[Any] = [s.encode("utf-8") if isinstance(s, str) else s for s in data]
    # Convert flag BaseModels to int
    values = [int(s) if isinstance(s, IntFlagModel) else s for s in values]
    struct = Struct(format_str)
    file.write(struct.pack(*values))


def _write_to_specification(file: BinaryIO, specification: dict, data: dict) -> None:
    format_str = f">{''.join(specification.values())}"
    data_1d: list[Any] = []
    for key, value in specification.items():
        if value[0].isdigit() and value[-1] in "iIlLqQfd":
            data_1d.extend(data[key])
        else:
            data_1d.append(data[key])
    _write_to_format_str(file, format_str, data_1d)


def _write_id(file: BinaryIO, id: ID) -> None:
    _write_to_specification(file, ModFileSpecification.ID, id.dict())


def _write_model_header(file: BinaryIO, header: ModelHeader) -> None:
    _write_to_specification(file, ModFileSpecification.MODEL_HEADER, dict(header))


def _write_object_header(file: BinaryIO, header: ObjectHeader) -> None:
    _write_to_specification(file, ModFileSpecification.OBJECT_HEADER, dict(header))


def _write_contour_header(file: BinaryIO, header: ContourHeader) -> None:
    _write_to_specification(file, ModFileSpecification.CONTOUR_HEADER, dict(header))


def _write_mesh_header(file: BinaryIO, header: MeshHeader) -> None:
    _write_to_specification(file, ModFileSpecification.MESH_HEADER, dict(header))


def _specification_size(specification: dict[str, str]) -> int:
    """Number of bytes a chunk following `specification` occupies on disk."""
    return calcsize(f">{''.join(specification.values())}")


def _write_imat(file: BinaryIO, imat: IMAT) -> None:
    _write_chunk_size(file, _specification_size(ModFileSpecification.IMAT))
    _write_to_specification(file, ModFileSpecification.IMAT, imat.dict())


def _write_minx(file: BinaryIO, minx: MINX) -> None:
    _write_chunk_size(file, _specification_size(ModFileSpecification.MINX))
    _write_to_specification(file, ModFileSpecification.MINX, minx.dict())


def _write_slicer_angle(file: BinaryIO, slicer_angle: SLAN) -> None:
    _write_chunk_size(file, _specification_size(ModFileSpecification.SLAN))
    _write_to_specification(file, ModFileSpecification.SLAN, slicer_angle.dict())


def _write_general_storage(file: BinaryIO, storages: list[GeneralStorage]) -> None:
    size = len(storages) * 12
    _write_chunk_size(file, size)
    for storage in storages:
        _write_to_format_str(file, ">hh", (storage.type, storage.flags))
        _write_type_union(file, storage.flags, storage.index)
        _write_type_union(file, storage.flags >> 2, storage.value)


def _write_type_union(
    file: BinaryIO,
    flags: int,
    value: int | float | tuple[int, int] | tuple[int, int, int, int],
) -> None:
    """Write a general storage type union, choosing the type from a 2-bit flag.

    Mirrors `parsers._parse_from_type_flags`: 0b00 int, 0b01 float,
    0b10 two shorts, 0b11 four bytes.
    """
    format_str = {0b00: ">i", 0b01: ">f", 0b10: ">2h", 0b11: ">4b"}[flags & 0b11]
    values = value if isinstance(value, tuple) else (value,)
    _write_to_format_str(file, format_str, values)


def _write_chunk_size(file: BinaryIO, size: int) -> None:
    file.write(size.to_bytes(4, byteorder="big"))


def _write_point_sizes(file: BinaryIO, point_sizes: np.ndarray) -> None:
    point_sizes = point_sizes.flatten()
    _write_control_sequence(file, "SIZE")
    _write_chunk_size(file, 4 * len(point_sizes))
    _write_to_format_str(file, f">{'f' * len(point_sizes)}", point_sizes)


def _write_control_sequence(file: BinaryIO, sequence: str) -> None:
    file.write(sequence.encode("utf-8"))


def _write_contour(file: BinaryIO, contour: Contour) -> None:
    _write_contour_header(file, contour.header)
    points = contour.points.flatten()
    _write_to_format_str(file, f">{'f' * len(points)}", points)

    if contour.point_sizes is not None:
        _write_point_sizes(file, contour.point_sizes)
    if contour.extra:
        _write_control_sequence(file, "COST")
        _write_general_storage(file, contour.extra)


def _write_mesh(file: BinaryIO, mesh: Mesh) -> None:
    _write_mesh_header(file, mesh.header)
    vertices = mesh.raw_vertices.flatten()
    indices = mesh.raw_indices.flatten()
    _write_to_format_str(file, f">{'f' * len(vertices)}", vertices)
    _write_to_format_str(file, f">{'i' * len(indices)}", indices)
    if mesh.extra:
        _write_control_sequence(file, "MEST")
        _write_general_storage(file, mesh.extra)


def _write_object(file: BinaryIO, obj: Object) -> None:
    _write_object_header(file, obj.header)
    for contour in obj.contours:
        _write_control_sequence(file, "CONT")
        _write_contour(file, contour)
    for mesh in obj.meshes:
        _write_control_sequence(file, "MESH")
        _write_mesh(file, mesh)
    if obj.imat:
        _write_control_sequence(file, "IMAT")
        _write_imat(file, obj.imat)
    if obj.extra:
        _write_control_sequence(file, "OBST")
        _write_general_storage(file, obj.extra)


def write_model(file: BinaryIO, model: ImodModel) -> None:
    """Write an IMOD model to a binary file."""
    model.update_sizes()
    _write_id(file, model.id)
    _write_model_header(file, model.header)
    for obj in model.objects:
        obj.update_sizes()
        _write_control_sequence(file, "OBJT")
        _write_object(file, obj)
    for slicer_angle in model.slicer_angles:
        _write_control_sequence(file, "SLAN")
        _write_slicer_angle(file, slicer_angle)
    if model.minx:
        _write_control_sequence(file, "MINX")
        _write_minx(file, model.minx)
    if model.extra:
        _write_control_sequence(file, "MOST")
        _write_general_storage(file, model.extra)
    _write_control_sequence(file, "IEOF")
