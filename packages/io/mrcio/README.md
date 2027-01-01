# mrcio

Read and write MRC files, on several threads.

```bash
pip install mrcio
```

```python
import mrcio

volume = mrcio.read("tomogram.mrc")  # a numpy array: z, y, x
volume = mrcio.read("tomogram.mrc", dtype="float32")  # converted as it is read
frames = mrcio.read("movie.mrc", sections=slice(0, 10))  # only the first ten

header = mrcio.read_header("tomogram.mrc")
header.shape, header.dtype, header.pixel_size  # Angstroms, z, y, x

mrcio.write("filtered.mrc", volume, pixel_size=header.pixel_size)
mrcio.write("tilts.mrc", tilts, pixel_size=1.35, image_stack=True, overwrite=True)
```

To read many files of one shape, read them into one array, which takes about half the
time for files in memory:

```python
volume = mrcio.read(paths[0], dtype="float32")
for path in paths:
    mrcio.read(path, dtype="float32", out=volume)
```

`mrcio.memmap` maps a file into memory, for data that doesn't fit there.

## What it reads and writes

- int8, int16, uint16, float16, float32 and complex64 data (modes 0, 1, 6, 12, 2 and
  4), as images, stacks of images, volumes and stacks of volumes. It also reads 4-bit
  data (mode 101) as uint8, and complex int16 (mode 3) as complex64.
- Files of either byte order, also those with a wrong machine stamp.
- Files compressed with gzip or bzip2 (`.mrc.gz`, `.mrc.bz2`), which is slower: one
  thread decompresses them.
- Bytes that IMOD wrote as unsigned, and marked so, are uint8.
- The extended header as bytes: `header.extended_header`, and what it holds in
  `header.exttype`.

A file is written under another name, and takes its own when it is complete. The
header's statistics are always those of the data.

## Speed

Milliseconds for 512 MB, with 16 threads of a 48-core Linux machine that was in use, on
files in memory (`benchmarks/bench_mrcio.py /dev/shm`):

| | mrcfile 1.5.4 | mrcio | mrcio without Mojo |
| --- | ---: | ---: | ---: |
| read float32 | 535 | 53 | 55 |
| read float16 as float32 | 1168 | 72 | 159 |
| read int8 as float32 | 1263 | 95 | 125 |
| write float32 | 832 | 323 | 500 |
| write float16 | 4051 | 283 | 853 |

A file that isn't in the page cache takes as long as the disk does.

Converting values, and the statistics of what is written, are done by
[Mojo](https://mojolang.org) kernels on Linux and Apple Silicon. They are compiled when
they are first needed. Elsewhere numpy does the same, with the same results.

[packages/mojo/mrcio](https://github.com/teamtomo/teamtomo/tree/main/packages/mojo/mrcio)
is the package for Mojo programs.
