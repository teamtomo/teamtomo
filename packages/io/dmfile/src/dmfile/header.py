"""The images that a DM file holds, as its tags describe them."""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

import numpy as np

from .tags import ArrayInFile

_COLOUR = {8, 23}
#: The types of images, by DigitalMicrograph's numbers. The others are packed.
_DTYPES = {
    1: "int16",
    2: "float32",
    3: "complex64",
    6: "uint8",
    7: "int32",
    8: "uint8",
    9: "int8",
    10: "uint16",
    11: "uint32",
    12: "float64",
    13: "complex128",
    14: "bool",
    23: "uint8",
    39: "int64",
    40: "uint64",
}
_ANGSTROMS = {"nm": 10.0, "A": 1.0, "Å": 1.0, "\u212b": 1.0, "pm": 0.01}
_ANGSTROMS |= {"um": 1e4, "µm": 1e4, "\u03bcm": 1e4}


@dataclasses.dataclass(frozen=True)
class DMImage:
    """One image, or stack of images, of a DM file.

    Values per axis are in the order of the axes of the data, slowest first: for
    an image y, x.

    Attributes
    ----------
    name
        The name of the image.
    shape
        The shape of the data. A colour image has a last axis of red, green, blue
        and alpha.
    dtype
        The type that the data is read as.
    pixel_size
        The size of a pixel along each axis but that of the colours, in `units`.
    units
        The units of `pixel_size`, as the file has them: ``"nm"``, ``"1/nm"``,
        ``""``, ...
    is_thumbnail
        Whether this is a small picture of another image in the file.
    tags
        All tags of the image: ``tags["ImageTags"]`` has those of the microscope
        and camera.
    data
        Where the data is in the file.
    is_colour
        Whether the last axis is that of the colours.
    """

    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    pixel_size: tuple[float, ...]
    units: tuple[str, ...]
    is_thumbnail: bool
    tags: dict[str, Any] = dataclasses.field(repr=False)
    data: ArrayInFile = dataclasses.field(repr=False)
    is_colour: bool = dataclasses.field(repr=False, default=False)

    @property
    def pixel_size_angstroms(self) -> tuple[float | None, ...]:
        """`pixel_size` in Angstroms: None for an axis that isn't a length."""
        return tuple(
            size * _ANGSTROMS[unit] if unit in _ANGSTROMS else None
            for size, unit in zip(self.pixel_size, self.units, strict=True)
        )


@dataclasses.dataclass(frozen=True)
class DMHeader:
    """What a DM file holds.

    Attributes
    ----------
    version
        3 or 4.
    images
        All images, with thumbnails.
    tags
        All tags of the file, as dicts, and lists where they have no names. Large
        arrays are left in the file, as `ArrayInFile`.
    """

    version: Literal[3, 4]
    images: tuple[DMImage, ...]
    tags: dict[str, Any] = dataclasses.field(repr=False)

    @property
    def image(self) -> DMImage:
        """The first image that is not a thumbnail."""
        for image in self.images:
            if not image.is_thumbnail:
                return image
        raise ValueError("the file holds no image")


def find_images(tags: dict[str, Any]) -> tuple[DMImage, ...]:
    """The images among the tags of a file."""
    entries = _items(tags.get("ImageList"))
    thumbnails = {
        thumbnail.get("ImageIndex")
        for thumbnail in _items(tags.get("Thumbnails"))
        if isinstance(thumbnail, dict)
    }
    if len(entries) < 2:
        thumbnails = set()  # of what?
    return tuple(
        _image(entry, i in thumbnails)
        for i, entry in enumerate(entries)
        if isinstance(entry, dict)
        and isinstance(entry.get("ImageData"), dict)
        and isinstance(entry["ImageData"].get("Data"), ArrayInFile)
    )


def _image(entry: dict[str, Any], is_thumbnail: bool) -> DMImage:
    description = entry["ImageData"]
    kind = description.get("DataType")
    if kind not in _DTYPES:
        raise ValueError(f"images of DigitalMicrograph's type {kind} can't be read")
    data: ArrayInFile = description["Data"]
    dtype = np.dtype(_DTYPES[kind])
    shape = tuple(int(n) for n in reversed(_items(description.get("Dimensions"))))
    calibrations = _items(description.get("Calibrations", {}).get("Dimension"))
    if len(calibrations) != len(shape):
        calibrations = [{}] * len(shape)
    colour = kind in _COLOUR
    if colour:
        shape = (*shape, 4)
    if int(np.prod(shape)) * dtype.itemsize != data.size * data.dtype.itemsize:
        raise ValueError(
            f"damaged: an image of shape {shape} has {data.size} values of {data.dtype}"
        )
    return DMImage(
        name=str(entry.get("Name", "")),
        shape=shape,
        dtype=dtype,
        pixel_size=tuple(float(c.get("Scale", 1)) for c in reversed(calibrations)),
        units=tuple(str(c.get("Units", "")) for c in reversed(calibrations)),
        is_thumbnail=is_thumbnail,
        tags=entry,
        data=data,
        is_colour=colour,
    )


def _items(group: Any) -> list[Any]:
    """The tags of a group, whether they have names or not."""
    if isinstance(group, dict):
        return list(group.values())
    return group if isinstance(group, list) else []
