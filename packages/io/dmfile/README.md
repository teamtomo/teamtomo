# dmfile

Read the files of Gatan's DigitalMicrograph (DM3 and DM4), such as gain references, on
several threads.

```bash
pip install dmfile
```

```python
import dmfile

gain = dmfile.read("gain.dm4")  # a numpy array: y, x
defects = dmfile.read("defects.dm4", dtype="float32")  # converted as it is read

header = dmfile.read_header("gain.dm4")
header.image.shape, header.image.dtype
header.image.pixel_size, header.image.units  # (0.098, 0.098), ("nm", "nm")
header.image.pixel_size_angstroms  # (0.98, 0.98)
header.image.tags["ImageTags"]["Microscope Info"]["Voltage"]
```

`dmfile.read(path, out=array)` reads into an array that there is already, which is faster.

`read` returns the first image that isn't a thumbnail. `header.images` lists all, and
`dmfile.read(path, image=0)` reads any of them. `header.tags` has every tag of the file,
as dicts, and lists where the tags have no names.

The first row of the array is the one at the top in DigitalMicrograph. Many programs
show the first row of an MRC file at the bottom: check whether a gain reference has to
be flipped to match a movie.

It reads real and complex images, stacks and colour images of either byte order. It
doesn't read packed complex images (Fourier transforms), and doesn't write files.

## Speed

Milliseconds for real gain references and defect maps in the page cache, with 16 threads
of a 48-core Linux machine that was in use (`benchmarks/bench_dmfile.py`):

| | ncempy 1.18 | dmfile |
| --- | ---: | ---: |
| 11520 x 8192 float32 | 153 | 42 |
| 5760 x 4096 uint16, as float32 | 81 | 14 |
| 5760 x 4096 uint8, as float32 | 50 | 13 |

Images that are stored as they are wanted are read by Python threads. Converting them is
done by [Mojo](https://mojolang.org) kernels on Linux and Apple Silicon, compiled when
they are first needed, and by numpy elsewhere, with the same results.

[packages/mojo/dmfile](https://github.com/teamtomo/teamtomo/tree/main/packages/mojo/dmfile)
is the package for Mojo programs.
