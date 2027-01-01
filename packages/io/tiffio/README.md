# tiffio

Read and write TIFF movies and gain references, on several threads.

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

tiffio.write("copy.tif", movie, pixel_size=0.83)  # packed with LZW
tiffio.write("gain.tif", gain, compression="deflate", overwrite=True)
```

To read many movies of one shape, read them into one array, which is faster:

```python
movie = tiffio.read(paths[0], dtype="float32")
for path in paths:
    tiffio.read(path, dtype="float32", out=movie)
```

## What it reads and writes

- Movies and images of 8, 16 and 32-bit integers, and of 16, 32 and 64-bit floating
  point numbers, in TIFF and BigTIFF files of either byte order.
- Packed with LZW or deflate, or not packed. It also reads differences along rows
  (predictor 2).

It has no tiles, colour images, 4-bit data or other compressions:
[tifffile](https://github.com/cgohlke/tifffile) does.

LZW packs frames of counted electrons best, and deflate floating point numbers, which
LZW can make larger. A file is written under another name, and takes its own when it is
complete. It is a BigTIFF file only from 4 GB on.

The first row of the array is the first of the file. `header.orientation` has the TIFF
orientation, which isn't applied.

Damaged deflate data is found by its checksum. LZW has none: damage that still can be
unpacked gives wrong pixels, with any reader.

## Speed

Milliseconds for the first 8 images of files in the page cache, on a 48-core Linux
machine that was in use (`benchmarks/bench_tiffio.py`):

| | tifffile, at its best | tiffio |
| --- | ---: | ---: |
| K3 movie of SerialEM, 11520 x 8184 uint8, LZW, 2 rows per strip | 699 | 108 |
| K3 movie of SerialEM, 5760 x 4092 uint8, LZW, 3 rows per strip | 263 | 53 |
| EER gain reference, 4096 x 4096 float32, LZW, one strip | 183 | 57 |

And for writing to memory (`benchmarks/bench_tiffio.py --write`):

| | tifffile, 16 threads | tiffio |
| --- | ---: | ---: |
| the first K3 movie, LZW | 506 | 383 |
| the first K3 movie, deflate | 1478 | 853 |
| the gain reference, LZW | 116 | 88 |
| the gain reference, deflate | 199 | 56 |

Files of many small strips gain the most, as tifffile handles each of them in Python.
An image that is one large strip, as EER gain references are, is unpacked by several
threads as well if it is packed with LZW: the data has points, evenly spaced in most
files, from which it can be unpacked without what is before. Without Mojo, each strip is
unpacked by one thread.

Strips are packed and unpacked by [Mojo](https://mojolang.org) kernels on Linux and Apple Silicon,
compiled when they are first needed. Elsewhere imagecodecs, zlib and numpy do the same,
with the same results.

[packages/mojo/tiffio](https://github.com/teamtomo/teamtomo/tree/main/packages/mojo/tiffio)
is the package for Mojo programs.
