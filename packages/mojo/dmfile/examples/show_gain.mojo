"""Print what a DM file holds, and the range of its first image.

    mojo run examples/show_gain.mojo examples/tiny.dm4
"""

from std.sys import argv

from dmfile import DMFile


def main() raises:
    var dm = DMFile(String(argv()[1]))
    print(dm, "with", len(dm.tags), "tags")
    for image in dm.images:
        var kind = "thumbnail" if image.is_thumbnail else "image"
        print(
            kind, repr(image.name), image.shape, image.pixel_size, image.units
        )

    var gain = dm.read()  # float32
    var low = gain.data[0]
    var high = low
    for value in gain.data:
        low = min(low, value)
        high = max(high, value)
    print("values from", low, "to", high)
