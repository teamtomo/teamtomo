# tiffio

Read TIFF movies and gain references, on several threads.

```bash
pip install tiffio
```

```python
import tiffio

movie = tiffio.read("movie.tif")  # a numpy array: frame, y, x
movie = tiffio.read("movie.tif", dtype="float32")  # converted as it is read
some = tiffio.read("movie.tif", frames=slice(0, 10))  # only the first ten
gain = tiffio.read("gain.gain")  # EER gain references are TIFF files too

header = tiffio.read_header("movie.tif")
header.shape, header.dtype
header.pixel_size  # Angstroms along y and x, or None
```

## What it reads

- Movies and images of 8, 16 and 32-bit integers, and of 16, 32 and 64-bit floating
  point numbers, in TIFF and BigTIFF files of either byte order.
- Packed with LZW or deflate, also as differences along rows (predictor 2), or not
  packed.

It doesn't read tiles, colour images, 4-bit data or other compressions, and doesn't
write files: [tifffile](https://github.com/cgohlke/tifffile) does all that.

The first row of the array is the first of the file. `header.orientation` has the TIFF
orientation, which isn't applied.

Damaged deflate data is found by its checksum. LZW has none: damage that still can be
unpacked gives wrong pixels, with any reader.

## Speed

Milliseconds for the first 8 images of files in the page cache, on a 48-core Linux
machine that was in use (`benchmarks/bench_tiffio.py`):

| | tifffile, at its best | tiffio |
| --- | ---: | ---: |
| K3 movie of SerialEM, 11520 x 8184 uint8, LZW, 2 rows per strip | 841 | 110 |
| K3 movie from EMPIAR, 5760 x 4092 uint8, LZW, 341 rows per strip | 68 | 35 |
| EER gain reference, 4096 x 4096 float32, LZW, one strip | 203 | 194 |

Each strip is unpacked by one thread. Files of many small strips gain the most, as
tifffile handles each of them in Python, and an image of one strip nothing.

Strips are unpacked by [Mojo](https://mojolang.org) kernels on Linux and Apple Silicon,
compiled when they are first needed. Elsewhere imagecodecs, zlib and numpy do the same,
with the same results.

[packages/mojo/tiffio](https://github.com/teamtomo/teamtomo/tree/main/packages/mojo/tiffio)
is the package for Mojo programs.
