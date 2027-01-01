"""Writes small DM3 and DM4 files, for the tests to read."""

import struct

import numpy as np

CODES = {"i2": 2, "i4": 3, "u2": 4, "u4": 5, "f4": 6, "f8": 7, "b1": 8, "i1": 9,
         "u1": 10, "i8": 11, "u8": 12}  # fmt: skip
IMAGE_TYPES = {"int16": 1, "float32": 2, "complex64": 3, "uint8": 6, "int32": 7,
               "int8": 9, "uint16": 10, "uint32": 11, "float64": 12,
               "complex128": 13, "bool": 14, "int64": 39, "uint64": 40}  # fmt: skip


def dm_file(tags, version=4, order="<"):
    """The bytes of a file: `tags` are dicts, lists (no names), and values.

    A value is an int (int32), a float (float32), a bool, a string, a tuple of
    floats (a struct), or an array.
    """
    size = ">Q" if version == 4 else ">I"

    def group(tags):
        named = tags.items() if isinstance(tags, dict) else [("", v) for v in tags]
        out = struct.pack(">2B", 0, 1) + struct.pack(size, len(tags))
        for name, value in named:
            is_group = isinstance(value, (dict, list))
            body = group(value) if is_group else data(value)
            name = name.encode("latin-1")
            out += struct.pack(">BH", 20 if is_group else 21, len(name)) + name
            if version == 4:
                out += struct.pack(size, len(body))
            out += body
        return out

    def data(value):
        if isinstance(value, bool):
            description, raw = [8], struct.pack("?", value)
        elif isinstance(value, int):
            description, raw = [3], struct.pack(f"{order}i", value)
        elif isinstance(value, float):
            description, raw = [6], struct.pack(f"{order}f", value)
        elif isinstance(value, tuple):
            description = [15, 0, len(value)] + [0, 6] * len(value)
            raw = struct.pack(f"{order}{len(value)}f", *value)
        elif isinstance(value, str):
            encoding = "utf-16-le" if order == "<" else "utf-16-be"
            raw = value.encode(encoding)
            description = [20, 4, len(raw) // 2]
        else:
            raw = value.astype(value.dtype.newbyteorder(order)).tobytes()
            code = value.dtype.str[1:]
            if value.dtype.kind == "c":  # an array of structs of two floats
                part = CODES[f"f{value.dtype.itemsize // 2}"]
                description = [20, 15, 0, 2, 0, part, 0, part, value.size]
            else:
                description = [20, CODES[code], value.size]
        numbers = struct.pack(size, len(description))
        numbers += b"".join(struct.pack(size, n) for n in description)
        return b"%%%%" + numbers + raw

    body = group(tags)
    return (
        struct.pack(">I", version)
        + struct.pack(size, len(body))
        + struct.pack(">I", order == "<")
        + body
        + b"\0" * 8
    )


def image_tags(array, pixel_sizes=None, units=None, name="", kind=None, **tags):
    """The tags of an image, as DigitalMicrograph nests them."""
    shape = array.shape
    pixel_sizes = pixel_sizes or [1.0] * len(shape)
    units = units or [""] * len(shape)
    calibrations = [
        {"Origin": 0.0, "Scale": float(size), "Units": unit}
        for size, unit in zip(reversed(pixel_sizes), reversed(units), strict=True)
    ]
    return {
        "ImageData": {
            "Calibrations": {"Dimension": calibrations},
            "Data": array.reshape(-1),
            "DataType": IMAGE_TYPES[array.dtype.name] if kind is None else kind,
            "Dimensions": [int(n) for n in reversed(shape)],
            "PixelDepth": array.itemsize,
        },
        "ImageTags": tags,
        "Name": name,
    }


def write_dm(path, images, version=4, order="<", thumbnail=True):
    """Write a file of images (`image_tags`), after a thumbnail by default."""
    tags = {}
    if thumbnail:
        small = np.arange(4 * 6, dtype="int32").reshape(4, 6) * 0x01020304
        images = [image_tags(small, kind=23), *images]
        tags["Thumbnails"] = [{"ImageIndex": 0}]
    path.write_bytes(dm_file({"ImageList": images, **tags}, version, order))
    return path
