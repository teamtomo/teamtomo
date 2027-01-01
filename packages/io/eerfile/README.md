# eerfile

[![License](https://img.shields.io/pypi/l/eerfile.svg?color=green)](https://github.com/teamtomo/teamtomo/raw/main/packages/io/eerfile/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/eerfile.svg?color=green)](https://pypi.org/project/eerfile)
[![Python Version](https://img.shields.io/pypi/pyversions/eerfile.svg?color=green)](https://python.org)

Read electron event representation (EER) movies, from Thermo Fisher Falcon 4,
4i and C cameras, into NumPy arrays or torch tensors.

EER movies are decoded natively, by [Mojo](https://www.modular.com/mojo)
kernels on the CPU and on CUDA and Apple GPUs. Decoding, rendering and summing
frames into groups happen in one pass. A whole 371-frame Falcon 4 movie becomes
grouped images in about 50 ms, more than 10x faster than tifffile + imagecodecs
(see [Performance](#performance)). Without the Mojo kernels, eerfile falls back
to tifffile + imagecodecs, as eerfile 0.0.4 did.

## Installation

```shell
pip install eerfile
```

On Linux (x86-64 and aarch64, glibc 2.34 or newer) and Apple Silicon macOS 15
or newer, this installs the Mojo compiler and runtime (`mojo` and `max`). The
kernels are compiled the first time they are used and then cached. On other
platforms, the reference decoder (tifffile + imagecodecs) runs.

On macOS, Apple's Metal Toolchain compiles the GPU kernels. Xcode 26 and newer
download it separately:

```shell
xcodebuild -downloadComponent MetalToolchain
```

Without it, the CPU kernels still run. Outputs on `mps` are then decoded on
the CPU and copied to the GPU.

## Usage

The functions of eerfile 0.0.4 work as before:

```python
import eerfile

# a movie rendered into output frames of 1 e-/A^2 each, as uint16 (n, h, w)
image = eerfile.render("movie.eer", dose_per_output_frame=1.0, total_fluence=50.0)

# every EER frame, as a bool array (n, h, w); or a range of frames
frames = eerfile.read("movie.eer")
frames = eerfile.read_frames("movie.eer", start_frame=10, end_frame=20)

header = eerfile.read_header("movie.eer")  # also EERHeader.from_file
```

The fast path to torch is `render_groups`. It sums consecutive EER frames into
groups, on the CPU or straight onto a GPU, at sensor resolution or 2x / 4x
super-resolution, and yields the groups one at a time, as `(h, w)` tensors:

```python
import torch
import eerfile

# 20 EER frames per output image, float32, on the GPU, 2x super-resolution
for image in eerfile.render_groups(
    "movie.eer", 20, super_resolution=2, device="cuda", dtype=torch.float32
):
    ...

# all groups as one (n, h, w) tensor, rendered in place (no copy)
images = torch.empty(eerfile.render_groups("movie.eer", 20).shape)
for _ in eerfile.render_groups("movie.eer", 20, out=images):
    pass

# any groups of frames (e.g. grouped by dose, or skipping some frames)
groups = eerfile.render_frame_groups("movie.eer", [[0, 1, 2], [3, 4], [7]])
```

Each kernel launch decodes `batch_size` groups at once into a tensor, and the
iterator yields views of it. A group you keep stays valid after later launches.
On the CPU, a launch's memory is used again by later ones, once you hold
none of its groups. The iterator has a `len()` and the `shape` of the whole
stack.

With `out=` (a contiguous tensor of that `shape`, and of the call's `dtype`
and `device`), each launch renders straight into its slice of `out` instead,
and the iterator yields views of `out`. Use it for the whole movie in one
tensor: `torch.stack(list(...))` holds every group and the stack at once,
twice the memory, and copies them.

`render_groups` arguments:

| argument | default | |
|---|---|---|
| `frames_per_group` | | EER frames summed into each output image |
| `super_resolution` | `1` | `1`, `2`, `4` (each axis capped at the file's sub-pixel resolution, as in tifffile) |
| `start`, `stop` | all | range of EER frames |
| `drop_incomplete` | `True` | drop a last, short group |
| `batch_size` | `"auto"` | groups decoded per launch: 8 on a GPU, 2 to 8 on the CPU; `None` for all at once (see [Batch size](#batch-size)) |
| `dtype` | `float32` | `float32`, `float16`, `int32`, `int16`, `uint16`, `uint8` or any other torch dtype; integer outputs wrap on overflow, as numpy does; `float16` rounds above 2048 counts |
| `device` | `"cpu"` | output device; on a GPU the frames are decoded there |
| `backend` | `None` | `"auto"`, `"mojo"` or `"reference"` (see below), fixed when you call `render_groups` |
| `threads` | torch's | most CPU threads |
| `out` | | a tensor to render every group into (see above) |

`read`, `read_frames` and `render` also take `super_resolution=` and
`backend=` as keyword arguments. Their defaults give the outputs of eerfile
0.0.4.

### Orientation

Frames are returned as they are stored, like RELION and tifffile do. That is also
how the `.gain` reference of the camera is stored, so the two match without a flip
if you read the `.gain` file as stored too (e.g. with tifffile). Some programs,
RELION included, flip other TIFF files upside down when they read them.

The orientation tag of the file is in `eerfile.read_header("movie.eer").orientation`.
Falcon 4 and 4i movies have 2: the first row is the top of the image and the first
column its *right* side. In an MRC file, the first row is the *bottom* of the image,
so for orientation 2:

- As an MRC image, a frame has the correct handedness as it is stored, but is rotated
  by 180° from the image SerialEM saves. `np.rot90(image, 2, axes=(-2, -1))` gives
  SerialEM's orientation, which the tilt axis angle and image shifts in its mdoc files
  refer to. Rotate the gain reference as well if you apply it after this.
- Don't mirror a frame left to right to apply the tag, unless you only display it with
  the first row at the top: in an MRC file that inverts the handedness.

### Backends

- `"mojo"`: the native decoder. It raises an error if the Mojo kernels cannot
  build or load.
- `"reference"`: tifffile + imagecodecs, as in eerfile 0.0.4.
- `"auto"` (default): Mojo when available. Otherwise it uses the reference and
  emits a `MojoFallbackWarning`, once per process, with the cause and a fix.
  `TEAMTOMO_MOJO_QUIET=1` silences it and `TEAMTOMO_MOJO_STRICT=1` raises
  `MojoFallbackError` instead of falling back. Files whose frames are split
  into several TIFF strips also use the reference. No Falcon file seen so far
  does this.

Choose a backend globally with `eerfile.set_backend(...)`, for a block of code
with `with eerfile.use_backend(...)`, for one call with `backend=`, or with the
`EERFILE_BACKEND` environment variable.

The two backends give identical outputs, bit for bit (see [Tests](#tests)).

## Performance

One public movie, [EMPIAR-10973](https://www.ebi.ac.uk/empiar/EMPIAR-10973/):
Falcon 4, 4096 x 4096, 371 frames, compression 65001, 145 MB, about 250,000
events per frame. Each time covers the whole call, from the file on disk to a
torch tensor of grouped images (float32, on the device, all groups in one
launch: `batch_size=None`): parsing the TIFF,
reading, decoding, rendering, summing, and any copy to the GPU. The machine is
an Apple M4 Pro (10 performance cores, torch's default of 10 threads) running
macOS 15.

- **Warm**: the best of 5 runs with the file in the page cache.
- **Cold**: the first read of a fresh copy written with `F_NOCACHE`, so it is
  read from the SSD.
- **Throughput**: EER frames per second, and compressed input in GB/s.

Whole movie, 371 frames, float32 output unless noted. Frames/s and GB/s are
for warm runs.

| method | device | factor | frames / group | warm ms | frames/s | GB/s | cold ms |
|---|---|---|---|---:|---:|---:|---:|
| eerfile 0.0.4 `render` (uint16) | cpu | 1x | 37 | 503 | 736 | 0.29 | 554 |
| tifffile + imagecodecs, torch sum | cpu | 1x | 37 | 1730 | 214 | 0.08 | 1771 |
| **Mojo** `render` (uint16) | cpu | 1x | 37 | **45** | 8215 | 3.21 | 120 |
| **Mojo** `render_groups` | cpu | 1x | 37 | **50** | 7464 | 2.92 | 129 |
| **Mojo** | mps | 1x | 37 | **49** | 7503 | 2.93 | 100 |
| tifffile + imagecodecs, torch sum | cpu | 2x | 37 | 7760 | 48 | 0.02 | 7825 |
| **Mojo** | cpu | 2x | 37 | **87** | 4244 | 1.66 | 162 |
| **Mojo** | mps | 2x | 37 | **76** | 4884 | 1.91 | 120 |
| tifffile + imagecodecs, torch sum | cpu | 4x | 92 | 57369 | 6 | 0.00 | 56688 |
| **Mojo** | cpu | 4x | 92 | **127** | 2887 | 1.13 | 198 |
| **Mojo** | mps | 4x | 92 | **94** | 3917 | 1.53 | 140 |

Summary:

- At 1x on the CPU, Mojo is 10x faster than eerfile 0.0.4 and 35x faster than
  tifffile with a torch sum.
- At 2x and 4x it is 90x and 450x faster than tifffile. Most of tifffile's
  time goes to materializing every frame at super-resolution (268 MB of bool
  per 4x frame) and summing it.
- Frames are decoded on the device of the output. For a GPU output that beats
  decoding on the CPU and copying at every factor; for a CPU output, decoding on
  an Apple GPU and copying back is slower than decoding on the CPU.

The CPU and GPU times above and below predate the decoding of several bitstreams
at once (see [Design](#design)). Before and after it, warm, best of 9 runs, all
groups in one launch into an existing tensor (`out=`), float32, 10 threads, M4
Pro:

| movie | factor | groups x frames | before ms | after ms |
|---|---|---|---:|---:|
| 603 frames, 286 MB | 1x | 10 x 60 | 86 | 36 |
| 603 frames, 286 MB | 2x | 3 x 100 | 53 | 29 |
| 603 frames, 286 MB | 4x | 1 x 150 | 33 | 21 |
| EMPIAR-10973 | 1x | 10 x 37 | 47 | 22 |
| EMPIAR-10973 | 2x | 3 x 61 | 29 | 16 |
| EMPIAR-10973 | 4x | 1 x 92 | 19 | 13 |

The CPU times above read through a memory map. Reading the whole file first
(see [Design](#design)), against the memory map with the same decoder: whole
movie, all groups in one launch, `out=`, float32, median of 8 runs each:

| movie | factor | device | cold before ms | cold after ms | warm before ms | warm after ms |
|---|---|---|---:|---:|---:|---:|
| 603 frames, 286 MB | 1x | cpu | 209 | 85 | 34 | 44 |
| 603 frames, 286 MB | 2x | cpu | 225 | 99 | 42 | 54 |
| 603 frames, 286 MB | 1x | mps | 174 | 108 | 68 | 54 |
| EMPIAR-10973 | 1x | cpu | 111 | 40 | 18 | 25 |
| EMPIAR-10973 | 4x | cpu | 127 | 72 | 39 | 48 |
| EMPIAR-10973 | 1x | mps | 88 | 64 | 37 | 35 |

Before, the GPU path read the span of the frames into memory rather than
mapping it, after walking the IFD chain on disk.

### Batch size

By default a launch on a GPU renders 8 groups, and one on the CPU about 32 frames, but
at least 2 groups and at most 8. On the CPU, a loop that keeps no group needs the memory
of two launches, which they use in turn: setting up new memory takes longer than decoding
into it, so small launches are faster. Milliseconds for the whole movie in the page
cache, float32, 24 threads of a 48-core Linux machine that was in use, medians, by
`batch_size` (groups of 20 frames, for which the default is 2):

| movie | factor | 1 | 2 \* | 4 | 8 | 8, new memory for each launch |
|---|---|---:|---:|---:|---:|---:|
| 371 frames, 145 MB | 1x | 176 | 182 | 219 | 267 | 301 |
| 371 frames, 145 MB | 2x | 261 | 310 | 444 | 672 | 740 |
| 819 frames, 177 MB | 1x | 256 | 245 | 328 | 380 | 609 |

The rest of this section was measured on an M4 Pro before memory was used again, when
the default was 8 everywhere.

The same movie streamed in groups of 9 frames (41 groups, float32, 67 MB a
group at 1x), each group dropped once the loop has it. Best of 10 warm runs
(5 at 4x). Peak memory is above what the process held before the first run.
The machine was busy: across repeated runs, CPU times moved by up to 30%
(`batch_size=1` at 1x took 106 to 138 ms).

| device | factor | `batch_size` | ms | EER frames/s | peak host MB | peak GPU MB |
|---|---|---:|---:|---:|---:|---:|
| cpu | 1x | 1 | 138 | 2665 | 139 | |
| cpu | 1x | 4 | 176 | 2094 | 620 | |
| cpu | 1x | 8 \* | 125 | 2961 | 1171 | |
| cpu | 1x | 16 | 124 | 2978 | 2205 | |
| cpu | 1x | all (41) | 118 | 3120 | 2898 | |
| mps | 1x | 1 | 114 | 3248 | 49 | 67 |
| mps | 1x | 4 | 96 | 3861 | 79 | 268 |
| mps | 1x | 8 \* | 85 | 4328 | 167 | 537 |
| mps | 1x | 16 | 87 | 4218 | 150 | 1074 |
| mps | 1x | all (41) | 80 | 4619 | 157 | 2751 |
| cpu | 4x | 1 | 327 | 220 | 2152 | |
| cpu | 4x | 8 = all (8) | 295 | 244 | 8625 | |
| mps | 4x | 1 | 71 | 1019 | 22 | 1074 |
| mps | 4x | 8 = all (8) | 66 | 1084 | 31 | 8590 |

(4x: the first 72 frames, 8 groups of 1 GB, so `batch_size=8` is all of
them.) \* `batch_size=8`, the default, at 1x: times and host memory from an
earlier run of the same script (the machine was later too busy to time it
again); its GPU memory is from a later run.

- Memory grows with `batch_size`. On the CPU the peak is about two launches'
  outputs, because the loop still holds the last group of one launch while the
  next one allocates.
- On the CPU, batch size changes throughput by at most about 20%, and not in
  order. Most of the time goes to faulting in the fresh pages of each new
  output tensor (allocating and touching 41 planes alone takes 70 to 140 ms),
  and macOS does that more slowly for some sizes (`batch_size` 3 to 8 at 1x).
- On an Apple GPU at 1x, larger batches are up to 1.4x faster (fewer launches
  and uploads). At 4x the work per group hides that, and they gain under 10%.
- A batch of 8 holds 0.5 GB per launch at 1x (about 1 GB at the peak) and
  gets most of the GPU's gain from batching. At 4x a launch of 8 is 8.6 GB:
  pass `batch_size=1` there to keep memory to about two groups.

The whole movie as one tensor (41 groups at 1x, 2.75 GB of float32):

| device | `batch_size` | how | ms | peak host MB | peak GPU MB |
|---|---:|---|---:|---:|---:|
| cpu | 8 | `torch.stack(list(...))` | 395 | 5505 | |
| cpu | 8 | `out=` | 120 | 2755 | |
| cpu | all (41) | `torch.stack(list(...))` | 385 | 5506 | |
| cpu | all (41) | `out=` | 107 | 2897 | |
| mps | 8 | `torch.stack(list(...))` | 111 | 168 | 5503 |
| mps | 8 | `out=` | 86 | 158 | 2751 |
| mps | all (41) | `torch.stack(list(...))` | 98 | 157 | 5503 |
| mps | all (41) | `out=` | 73 | 157 | 2751 |

Peak GPU memory is torch's allocated memory as each group is yielded, which
misses the second launch's output while it overlaps with the first; the
compressed frames uploaded per launch (a few MB per group) are not counted.
Reproduce with `benchmarks/bench_batch_size.py` (`--collect stack out` for
the second table).

Reproduce the numbers with `benchmarks/bench_eerfile.py` (`--help` lists the
options). The machine was not idle during these runs, so treat differences of
about 10% as noise.

CUDA: the GPU kernel compiles for `sm_80` (`mojo build --target-accelerator
nvidia:sm_80`; the PTX has the four kernel variants, with 32-bit atomics), but has not been run on an NVIDIA
GPU here. On CUDA, frames are decoded on the GPU by default. The compressed
frames are 10 to 200x smaller than the output, so they are what crosses PCIe.

## Design

**TIFF.** EER files are BigTIFF (classic TIFF is also read), one page per frame
and one strip per page. eerfile walks the IFD chain itself, with `struct` on a
memory map, which takes about 1 ms for 371 frames. tifffile takes 10 to 15 ms.
The metadata XML is parsed by tifffile's `eer_xml_metadata`.

**I/O.** There is one way to read, tuned for a movie that is read once. When a
call uses every frame, the whole file is read into memory in parallel 8 MB
chunks and its TIFF structure is parsed from there. `render_groups` doesn't wait for all
of it: it walks the IFD chain on disk meanwhile, and each launch waits for the chunks
with its own frames. Walking the IFD chain on
disk instead takes one small read per frame, each waiting for the last: 16 to 46
ms on a cold file, against about 1 ms in memory. For some of the frames
(`start`, `stop`, `read_frames`, `render_frame_groups`), and for files over 1 GiB,
the chain is walked on disk and the span of a launch's frames is read, for
`render_groups` while the launch before it is rendered. The
compressed bytes are held until the last launch. The file is read whole only
if the Mojo CPU kernels load, and is dropped as soon as its frames turn out to
need the reference decoder (several strips per frame), which reads the file
itself. A memory map is 6 to 12 ms
faster when the file is in the page cache, but about 2.5x slower when it is not.

**CPU decode.** It runs in two passes, neither of which needs atomics.

1. *Index*: parallel over frames. Each frame's bitstream is parsed once, and
   a checkpoint (bit position, pixel) is recorded wherever the pixel index
   crosses a band boundary. A band is a block of whole rows (at least
   one), sized so that one output band of 8-bit counts fits in L1 (64 KiB).
2. *Render*: parallel over (group, band) pairs. Each work item decodes its
   band of every frame in its group, starting from the frame's checkpoint, and
   writes their sum to the output. Groups of few frames get several bands per
   item. Bands stay in cache, and no two
   items write the same memory, so there are no atomics and no per-frame
   images. The index costs about one fast scan of the input.

The hot loop:

- Reads one unaligned 64-bit word per several codes (8 codes of 7 bits from
  57 valid bits).
- Handles continuation codes (`skip == 2^n - 1`) without branches.
- Turns sub-pixel bits into output offsets with a small table, and divides by
  the row width with a multiply-shift.
- Decodes six bitstreams at once on each thread (`eer_lanes.mojo`). Where a
  code starts depends on the value of the one before it, so one stream is a
  serial chain that leaves most of a core idle. Six frames (or six bands of a
  frame) advance in lockstep, one code of each in turn, and the core runs their
  instructions in parallel. The lanes are scalar: keeping them in SIMD registers
  was slower (Apple M4 Pro), as every lane has its own load and scattered add.

The render pass counts events in an 8-bit buffer of one band, which fits in L1
(a frame has at most one event per pixel, so up to 255 frames can't overflow
it), then widens it into the output with SIMD.

Single-threaded, both passes together take about 1.1 ns per event at 1x, 2.1 ns
at 2x and 3.1 ns at 4x (48 frames of 326,000 events, float32).

**GPU decode** (CUDA, Metal).

1. The CPU builds the same index. It takes about 30 ms and is the same work
   as on the CPU path.
2. The compressed span, frame table and checkpoints are uploaded: one copy of
   the input, about 100x smaller than a float32 output at 4x.
3. One kernel runs a thread per (frame, band), with a band of 4096 sensor
   pixels (about 60 events). Neighbouring threads take the same band of
   consecutive frames, so their 32-bit atomic adds hit the same few cache
   lines. Reading frame-major instead was 3x slower.

The bitstream is read as two aligned 32-bit words per peek.

An earlier design indexed on the GPU too, with one thread per frame (a
whole-frame scan on a single thread). That alone took 130 to 170 ms, slower
than the whole CPU path, so it was dropped.

int32 and float32 outputs are accumulated in place. Other dtypes go through
an int32 buffer.

**What is fused.** Reading, decoding, super-resolution rendering, grouping
and the dtype conversion all happen in one pass over the compressed bytes.
For CPU outputs, nothing is materialized but the output.

## Format notes

These notes come from the published EER description, imagecodecs'
`imcd_eer_decode` (BSD-3) and tifffile (BSD-3). No GPL implementation was
consulted for the code.

- **Compression and code layout.** Each frame is an LSB-first bitstream of
  codes: a run of `skipbits` bits, then `horzbits + vertbits` sub-pixel bits.
  The compression tag gives the code lengths:
  - 65000: 8 / 2 / 2
  - 65001: 7 / 2 / 2
  - 65002: read from tags 65007 / 65008 / 65009 (defaults 7 / 2 / 2)
- **Runs and events.** A run equal to `2^skipbits - 1` advances the pixel
  index by that much and records no event (and has no sub-pixel bits).
  Otherwise there is an event at `pixel + run`, and the next pixel index is
  `pixel + run + 1`.
- **Sub-pixel bits.** They are stored XOR'd with the bit count: the
  horizontal position is `(bits ^ horzbits) >> (horzbits - level)`.
- **Super-resolution.** It scales each axis by `2^min(bits, level)`, as
  tifffile does.
- **End of a frame.** Decoding stops at the end of the stream (when a whole
  code no longer fits), or when the pixel index reaches the frame size. A run
  past the end of a frame is a corrupt frame: imagecodecs raises an error, and
  so does eerfile (`DecodeError`). Bytes after the last code are read as codes
  if a whole one fits, as imagecodecs does.
- **Pages.** A first page with compression 1 (an integrated image) is
  skipped. The orientation tag is not applied (see [Orientation](#orientation)).
- **Gain references.** No gain reference is applied. EER gain references come
  as separate files and must be applied to the rendered output.

## Tests

```shell
uv run pytest packages/io/eerfile             # fast (synthetic movies)
uv run pytest packages/io/eerfile -m slow     # also the real movie
```

**Fast tests.** `eerfile.testing` has a synthetic EER *encoder*, the inverse
of the decoder, which writes TIFF files directly. The tests first check that
imagecodecs decodes its movies to exactly the encoded events. Then the Mojo
decoder must equal tifffile + imagecodecs bit for bit, on CPU and on every
GPU present, for:

- compressions 65000, 65001 and 65002 (code lengths 7/2/2, 6/1/3 and 9/3/3)
- super-resolution 1, 2, 4 and 8
- every output dtype
- band sizes from 1 pixel to a whole frame
- empty, sparse, dense and fully exposed frames
- unterminated streams with arbitrary trailing bytes
- both byte orders, integrated first pages and classic TIFF
- `read`, `read_frames` and `render`

They also check that grouping equals summing the frames, and that a corrupt
frame raises an error.

**Slow tests.** The slow tests compare the whole EMPIAR-10973 movie the same
way: event positions at 1x, 2x and 4x, `render`, and groups on CPU and GPU.
The movie is downloaded on first use, to `$TEAMTOMO_TEST_DATA/eerfile` or
`~/.cache/eerfile-test-data/empiar-10973`, and checked against a pinned
SHA-256.

The tests of eerfile 0.0.4 also run, against the reference backend. Two of them
changed: `read_frames` now asks tifffile for `series=0`, so that an integrated
image stored before the frames is not read as frame 0.

## Acknowledgements

The reference backend and the metadata parsing use
[tifffile](https://github.com/cgohlke/tifffile/) and
[imagecodecs](https://github.com/cgohlke/imagecodecs/) by Christoph Gohlke
(BSD-3), whose EER decoder defines the outputs the Mojo decoder reproduces.
