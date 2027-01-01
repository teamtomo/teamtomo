"""Write a small tomogram, read it, and write it with its contrast inverted.

    mojo run examples/invert.mojo
"""

from std.os.path import join
from std.tempfile import TemporaryDirectory

from mrcio import MRCArray, MRCFile, write_mrc


def main() raises:
    with TemporaryDirectory() as directory:
        var path = join(directory, "tomogram.mrc")
        var values = List[Int8](length=16 * 64 * 64, fill=0)
        for i in range(len(values)):
            values[i] = Int8(i % 100)
        write_mrc(path, MRCArray(values^, 16, 64, 64), pixel_size=10)

        var mrc = MRCFile(path)
        print(mrc, "voxels of", mrc.header.pixel_size[2], "Angstroms")
        var volume = mrc.read()  # float32, whatever is in the file
        for i in range(len(volume.data)):
            volume.data[i] = -volume.data[i]
        var inverted = join(directory, "inverted.mrc")
        write_mrc(inverted, volume, pixel_size=mrc.header.pixel_size[2])
        var header = MRCFile(inverted).header.copy()
        print("from", header.minimum, "to", header.maximum)
