# eerfile

Read EER (electron event representation) movies in Mojo: decode them, render them
at up to 4x super-resolution and sum their frames into dose fractions, in one pass,
on the CPU or the GPU. No Python is involved. The conda package holds Mojo source,
for Mojo 1.3.

## Install

With [pixi](https://pixi.sh), from the mojo-forge channel:

```toml
[workspace]
channels = ["https://prefix.dev/mojo-forge", "https://conda.modular.com/max", "conda-forge"]

[dependencies]
eerfile = "*"
```

## Use

```mojo
from max.gpu.host import DeviceContext
from eerfile import EERFile


def main() raises:
    var movie = EERFile("movie.eer")
    print(movie)  # EERFile(movie.eer: 371 frames of 4096 x 4096)

    # float32 images, each the sum of 40 frames
    var images = movie.render(frames_per_group=40)
    print(len(images), images.height, images.width, images[0, 100, 200])

    # 8192 x 8192 images, from the events' positions within the pixels
    var fine = movie.render[DType.uint8](40, super_resolution=2)

    # the same on a GPU, where the images stay until they are copied
    var on_gpu = movie.render(DeviceContext(), 40)
    var copied = on_gpu.to_host()
```

`EERFile(path)` reads where the frames are, and the metadata. `render` reads the
frames it needs. `EERFile(path, in_memory=True)` reads the whole file once, for
slow disks and repeated renders.

| `EERFile` | Gives |
| --- | --- |
| `n_frames()`, `height()`, `width()` | the shape of the movie |
| `header` | the metadata: `exposure_time()`, `total_dose()`, `pixel_height()`, ..., each None if the file lacks it, and every item as text in `header.metadata` |
| `orientation()` | the TIFF orientation tag. It is not applied |
| `max_super_resolution()` | the finest factor that the file records (4 for Falcon 4) |
| `event_counts()` | the electron events in each frame |
| `render(frames_per_group, ...)` | sums of consecutive frames; also `start`, `stop`, `drop_incomplete` |
| `render(groups, ...)` | sums of any lists of frames, e.g. `[[0, 1], [5, 9]]` |

With a `DeviceContext` as first argument, `render` runs on that GPU and returns a
`DeviceImageStack`, whose `buffer` is a `DeviceBuffer`. Otherwise it runs on the
CPU's cores and returns an `ImageStack`: `images[i, row, column]`,
`images.image(i)` (a `Span`), and `images.data` (a `List`).

Images are float32 by default. On the CPU they can also be int32, int16, uint16 or
uint8, and on a GPU int32. The integers wrap when they overflow.

To run the example: `mojo run examples/render_movie.mojo examples/tiny.eer 5`.

## What it reads

Compressions 65000, 65001 and 65002, in BigTIFF and classic TIFF files of either
byte order, with or without an integrated image before the frames. It refuses
frames that are split into several strips. It does not write EER files, or apply
gain references.

## Develop

From the root of the TeamTomo repository:

```bash
cd packages/mojo/eerfile
mojo run -I src tests/test_movie.mojo
rattler-build build --recipe conda.recipe -c https://conda.modular.com/max -c conda-forge
```

The Python package
[eerfile](https://github.com/teamtomo/teamtomo/tree/main/packages/io/eerfile) links
to this source, and compiles its decoder from it. Its tests compare both with
tifffile and imagecodecs, bit for bit, and run the tests here.

## Credits

Written by Alister Burt and the TeamTomo contributors, from the Mojo decoder of
the Python eerfile.

- [tifffile](https://github.com/cgohlke/tifffile) and
  [imagecodecs](https://github.com/cgohlke/imagecodecs), by Christoph Gohlke
  (BSD-3): their EER decoder defines the output that this one reproduces.
- The format: [Guo et al. (2020)](https://doi.org/10.1107/S205225252000929X).

BSD 3-Clause, see [LICENSE](LICENSE).
