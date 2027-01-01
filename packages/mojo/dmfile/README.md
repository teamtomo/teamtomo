# dmfile

Read the files of Gatan's DigitalMicrograph (DM3 and DM4), such as gain references, in
Mojo, on several threads. No Python is involved. The conda package holds Mojo source, for
Mojo 1.3.

## Install

With [pixi](https://pixi.sh), from the mojo-forge channel:

```toml
[workspace]
channels = ["https://prefix.dev/mojo-forge", "https://conda.modular.com/max", "conda-forge"]

[dependencies]
dmfile = "*"
```

## Use

```mojo
from dmfile import DMFile


def main() raises:
    var dm = DMFile("gain.dm4")  # reads the tags
    print(dm.image().shape, dm.image().pixel_size, dm.image().units)
    print(dm.tags.float("ImageList.1.ImageTags.Microscope Info.Voltage"))

    var gain = dm.read()  # float32, whatever the file holds
    print(gain[0, 200, 300])  # image, row, column
```

`read` reads the first image that isn't a thumbnail, and `images` lists all. Tags are
found by their names, joined with dots; those without a name by their position, from 0.
It reads real images and stacks, of either byte order. It doesn't read complex or colour
images, which the Python package does.

To run the example: `mojo run examples/show_gain.mojo examples/tiny.dm4`.

## Develop

From the root of the TeamTomo repository:

```bash
cd packages/mojo/dmfile
mojo run -I src tests/test_dm.mojo
rattler-build build --recipe conda.recipe -c https://conda.modular.com/max -c conda-forge
```

The Python package
[dmfile](https://github.com/teamtomo/teamtomo/tree/main/packages/io/dmfile) links to this
source, and compiles its kernels from it. Its tests compare the two, and run the tests
here. `arrays.mojo` and `files.mojo` are the same in mrcio, which those tests check.

BSD 3-Clause, see [LICENSE](LICENSE).
