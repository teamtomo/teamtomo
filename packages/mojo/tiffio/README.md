# tiffio

Read and write TIFF movies and gain references in Mojo, on several threads. No Python is
involved. The conda package holds Mojo source, for Mojo 1.3.

## Install

With [pixi](https://pixi.sh), from the mojo-forge channel:

```toml
[workspace]
channels = ["https://prefix.dev/mojo-forge", "https://conda.modular.com/max", "conda-forge"]

[dependencies]
tiffio = "*"
```

## Use

```mojo
from tiffio import TIFFFile, write_tiff


def main() raises:
    var movie = TIFFFile("movie.tif")  # reads the tags
    print(movie.header.n_images, movie.header.height, movie.header.width)

    var frames = movie.read()  # float32, whatever the file holds
    print(frames[0, 200, 300])  # image, row, column
    var some = movie.read[DType.uint8](0, 10)  # ten images, as they are stored

    write_tiff("ten.tif", some, pixel_size=0.83)  # packed with LZW
```

It reads images of integers of 8, 16 and 32 bits and floating point numbers of 16, 32
and 64, stored as strips that are packed with LZW or deflate, or not at all, in TIFF and
BigTIFF files of either byte order. It doesn't read tiles or colour images. It writes
BigTIFF files, packed with LZW (`compression="lzw"`), which suits frames of counted
electrons, with deflate (`"deflate"`), which suits floating point numbers, or not at all
(`"none"`). All packing and unpacking is written in Mojo.

To run the example: `mojo run examples/show_movie.mojo examples/tiny.tif`.

## Develop

From the root of the TeamTomo repository:

```bash
cd packages/mojo/tiffio
mojo run -I src tests/test_tiff.mojo
rattler-build build --recipe conda.recipe -c https://conda.modular.com/max -c conda-forge
```

The Python package
[tiffio](https://github.com/teamtomo/teamtomo/tree/main/packages/io/tiffio) links to this
source, and compiles its kernels from it. Its tests compare both with tifffile, and run
the tests here.

BSD 3-Clause, see [LICENSE](LICENSE).
