# mrcio

Read and write MRC files in Mojo, on several threads. No Python is involved. The conda package holds Mojo source, for
Mojo 1.3.

## Install

With [pixi](https://pixi.sh), from the mojo-forge channel:

```toml
[workspace]
channels = ["https://prefix.dev/mojo-forge", "https://conda.modular.com/max", "conda-forge"]

[dependencies]
mrcio = "*"
```

## Use

```mojo
from mrcio import MRCFile, write_mrc


def main() raises:
    var mrc = MRCFile("tomogram.mrc")  # reads the header
    print(mrc.header.n_sections, mrc.header.pixel_size[2])

    var volume = mrc.read()  # float32, whatever the file holds
    print(volume[10, 200, 300])
    var some = mrc.read[DType.int8](0, 10)  # ten sections, as they are stored

    write_mrc("copy.mrc", volume, pixel_size=mrc.header.pixel_size[2])
```

It reads and writes int8, int16, uint16, float16 and float32 data, and reads files of
either byte order. It doesn't read complex, 4-bit or compressed data, which the Python
package does. Lists of sizes are in the order z, y, x.

To run the example: `mojo run examples/invert.mojo`.

## Develop

From the root of the TeamTomo repository:

```bash
cd packages/mojo/mrcio
mojo run -I src tests/test_mrc.mojo
rattler-build build --recipe conda.recipe -c https://conda.modular.com/max -c conda-forge
```

The Python package
[mrcio](https://github.com/teamtomo/teamtomo/tree/main/packages/io/mrcio) links to this
source, and compiles its kernels from it. Its tests compare the two, and run the tests
here. `arrays.mojo` and `files.mojo` are the same in dmfile, which those tests check.

BSD 3-Clause, see [LICENSE](LICENSE).
