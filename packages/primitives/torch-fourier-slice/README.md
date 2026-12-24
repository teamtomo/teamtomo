# torch-fourier-slice

[![License](https://img.shields.io/pypi/l/torch-fourier-slice.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/primitives/torch-fourier-slice/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-fourier-slice.svg?color=green)](https://pypi.org/project/torch-fourier-slice)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-fourier-slice.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Fourier slice extraction/insertion from 2D images and 3D volumes in PyTorch.

## Overview

This package provides a simple API for back projection (reconstruction) and forward projection of 3D volumes using Fourier slice insertion and extraction. This can be done for

* single volumes with `project_3d_to_2d()` and `backproject_2d_to_3d()`
* and multichannel volumes with `project_3d_to_2d_multichannel()` and `backproject_2d_to_3d_multichannel()`

There are also some lower order layers in the package that run directly on Fourier transforms of volumes/images which can be relevant if the fourier transform can be precalculated:

* central slices of 3D volumes: `extract_central_slices_rfft_3d()`, `insert_central_slices_rfft_3d()`
* central lines of 3D volumes: `extract_central_lines_rfft_3d()`, `insert_central_lines_rfft_3d()`
* central lines of 2D images: `extract_central_lines_rfft_2d()`, `insert_central_lines_rfft_2d()`

each with a `_multichannel` version. These take the rfft with DC at the array origin, as `torch.fft.rfftn` returns it (not fftshifted).

The package also provides a use case for extracting common lines from 2D images with `project_2d_to_1d` which can be useful for tilt-axis angle optimization in cryo-ET.

### Backends

Every function runs on one of two backends, which give the same results:

* **`mojo`**: compute kernels written in [Mojo](https://www.modular.com/mojo).
  They run multithreaded on the CPU, or on the GPU the input tensor is on
  (CUDA, any device index, or Apple's `mps`).
* **`reference`**: the same operations in plain torch. Always available and
  slower. On `main` before the 0.7.0 release it was called `torch`, which still
  works but warns a `DeprecationWarning`.

The default, `auto`, uses the Mojo kernels and falls back to the reference
backend when they can't be used. That happens:

* where `mojo` isn't installed (see [Installation](#installation));
* when the kernels fail to build or load;
* in a process forked after the kernels were loaded. The
  Mojo runtime's threads don't survive `fork()`. Start workers with the `spawn`
  method, e.g. `DataLoader(..., multiprocessing_context="spawn")`, to use the
  kernels in them. A worker forked from a parent that has only imported the
  package is fine;
* for inputs of `torch.func` transforms and forward-mode autodiff, which the
  kernels don't support.

When `auto` falls back, every function keeps working, and a
`MojoFallbackWarning` says so, once per process (per reason for single calls):
what happened, the cause, and a fix that works on your platform. For example,
on Linux with a glibc older than 2.34 it explains how to run in a container
that has the Mojo kernels. Two environment variables change this, for every
TeamTomo package with Mojo kernels:

```bash
export TEAMTOMO_MOJO_QUIET=1   # no fallback warnings
export TEAMTOMO_MOJO_STRICT=1  # raise MojoFallbackError instead of falling back
```

The warnings about single calls (e.g. a `float64` input) are
`MojoSlowCallWarning`s, a kind of `MojoFallbackWarning`, so you can filter them
on their own, e.g. `warnings.simplefilter("ignore", tfs.MojoSlowCallWarning)`.

The kernels provide first derivatives, and raise when asked for a second one.
For higher-order derivatives use the reference backend.

The CPU kernels use at most `torch.get_num_threads()` threads, and fewer for
small inputs, which run on the calling thread.

```python
import torch_fourier_slice as tfs

tfs.mojo_kernels_available()  # True if the CPU kernels built and loaded
tfs.mojo_kernels_available("mps")  # the same for the GPU kernels ("cuda" or "mps")
tfs.set_backend("reference")  # "auto" (default), "mojo" or "reference", process-wide
with tfs.use_backend("mojo"):  # for this block and thread; raises instead of falling back
    ...
tfs.reference.project_3d_to_2d(volume, rotation_matrices)  # always the reference backend
```

The `TORCH_FOURIER_SLICE_BACKEND` environment variable sets the default.

The kernels are compiled the first time a function needs them, which takes
about half a minute, once per machine and environment. The build is cached in
`__mojocache__` next to the package's Mojo sources, or in
`~/.cache/teamtomo-mojo` when those are read-only. Set `TEAMTOMO_MOJO_CACHE_DIR`
to keep it elsewhere. A build is specific to the CPU model, the GPU, the Mojo
version and the Python environment; machines that share an environment each get
their own.

Insertion on the Mojo backend sums in a different order from run to run, so its
results are reproducible to float32 rounding, not bit for bit.

### Location of Implementation Code

The underlying Fourier slice operation can be executed though the Mojo kernels or
through the reference backend in plain PyTorch. Public functions accept the same
arguments, checks inputs for correctness, and then dispatches work to the
appropriate backend.
The table below indicates where the _actual implementation_ of each function lives.

| Function | reference backend | Mojo backend: `autograd.Function` → per-pixel op |
| --- | --- | --- |
| `extract_central_slices_rfft_3d` | `reference/_slice.py`: `extract_slices_3d` | `_backend/_slice_3d.py`: `ExtractSlices3D` → `_backend/_mojo/_slice_3d.mojo`: `_extract_slice_3d_pixel` |
| `insert_central_slices_rfft_3d` | `reference/_slice.py`: `insert_slices_3d` | `_backend/_slice_3d.py`: `InsertSlices3D` → `_backend/_mojo/_slice_3d.mojo`: `_insert_slice_3d_pixel` |
| `extract_central_lines_rfft_3d` | `reference/_line.py`: `extract_lines_3d` | `_backend/_line_3d.py`: `ExtractLines3D` → `_backend/_mojo/_line_3d.mojo`: `_extract_line_3d_pixel` |
| `insert_central_lines_rfft_3d` | `reference/_line.py`: `insert_lines_3d` | `_backend/_line_3d.py`: `InsertLines3D` → `_backend/_mojo/_line_3d.mojo`: `_insert_line_3d_pixel` |
| `extract_central_lines_rfft_2d` | `reference/_line.py`: `extract_lines_2d` | `_backend/_line_2d.py`: `ExtractLines2D` → `_backend/_mojo/_line_2d.mojo`: `_extract_line_2d_pixel` |
| `insert_central_lines_rfft_2d` | `reference/_line.py`: `insert_lines_2d` | `_backend/_line_2d.py`: `InsertLines2D` → `_backend/_mojo/_line_2d.mojo`: `_insert_line_2d_pixel` |
| interpolation, shared by all of the above | `reference/_rfft.py`: `gather` (extraction), `scatter_add_` (insertion) | `_backend/_mojo/_gather.mojo`: `_interp_3d`, `_interp_2d`; `_backend/_mojo/_scatter.mojo`: `_splat_3d`, `_splat_2d` |

## Rotation convention

The two layers interpret a rotation matrix `R` in opposite directions.

* **Real-space functions** (`project_3d_to_2d()`, `backproject_2d_to_3d()` and their
  multichannel versions) take an **active** rotation. The projection is
  of the volume rotated by `R`, viewed along z.
  Backprojection takes the same matrices that produced the images.
* **Fourier-space functions** (`extract_central_slices_rfft_*()`,
  `insert_central_slices_rfft_*()`) take a **passive** rotation. `R` rotates the central slice's frequency coordinates from
  the image frame into the volume frame, so the slice extracted with `R` is that
  of the volume rotated by `R.T`.

For the same image, the Fourier-space functions therefore need the transpose of the
matrix the real-space functions take:

```python
project_3d_to_2d(volume, R)  # volume rotated by R, projected along z
extract_central_slices_rfft_3d(volume_rfft, R.mT)  # the same projection, in Fourier space
```

Matrices left-multiply column vectors containing zyx coordinates, ordered like
the array axes, and shifts are zyx (3D) and yx (2D).

scipy (like most rotation libraries) builds matrices for xyz vectors. Reverse both
axes to get the same rotation of zyx vectors, e.g. from ZYZ Euler angles:

```python
import torch
from scipy.spatial.transform import Rotation

R_xyz = Rotation.from_euler("ZYZ", (phi, theta, psi), degrees=True).as_matrix()
R = torch.flip(torch.tensor(R_xyz), dims=(-2, -1))  # zyx
```

`R.T` then corresponds to `("ZYZ", (-psi, -theta, -phi))`. Uniformly random
rotations, as in the examples below, need no flip: they are as random in either order.

Central lines are posed by a direction instead. `project_2d_to_1d()` projects
the image onto the direction: the line runs along it, and the image is summed
perpendicular to it, so the direction `(0, 1)` gives the sum over y as a function
of x. The Fourier-space line functions take the line's direction in frequency
space. Directions are yx unit vectors.

> **Changed in 0.7.0:** the real-space functions used to take the passive rotation,
> the same as the Fourier-space functions. To keep results from older code, pass
> `R.mT` (the transpose) to the real-space functions.

## Installation

```bash
pip install torch-fourier-slice
```

On Linux (x86-64 and aarch64, glibc 2.34 or newer, e.g. Ubuntu 22.04, Debian 12,
RHEL 9) and Apple Silicon macOS 15 or newer, this installs the Mojo compiler and
runtime (`mojo` and `max`, about 1 GB) for the kernels. On Windows and Intel
macOS they are not installed and the reference backend runs, with a
`MojoFallbackWarning` that says what, if anything, gets you the kernels there.

`mojo` and `max` have no wheels for Linux with an older glibc (RHEL / Rocky 8,
Ubuntu 20.04), and pip then cannot install this package with its dependencies.
Install it without them, and its other dependencies yourself:

```bash
pip install --no-deps torch-fourier-slice teamtomo-mojo-utils
pip install torch torch-grid-utils torch-ctf
```

The reference backend then runs. To use the kernels there, run in a container with
a newer glibc, which can still use the GPU. On a Rocky Linux 8 A100 cluster this
works with Apptainer (Docker: `docker run --gpus all -it gcc:13`):

```bash
apptainer exec --nv docker://gcc:13 bash  # Debian 12, glibc 2.36; bring your own Python
# or docker://python:3.12-bookworm, the same base with Python 3.12
pip install torch-fourier-slice
```

On macOS the GPU kernels are compiled with Apple's Metal Toolchain, which Xcode
26 and newer download separately:

```bash
xcodebuild -downloadComponent MetalToolchain
```

Without it the CPU kernels still run, and tensors on `mps` use the torch
backend, with a `MojoFallbackWarning`.

## Usage

### Single volume
```python
import torch
from scipy.stats import special_ortho_group
from torch_fourier_slice import project_3d_to_2d, backproject_2d_to_3d

# start with a volume
volume = torch.rand((30, 30, 30))

# and some random rotations
rotation_matrices = torch.tensor(special_ortho_group.rvs(dim=3, size=10))
# shape is (10, 3, 3)

# forward project the volume, provides 10 projection images
projections = project_3d_to_2d(volume, rotation_matrices)
# shape is (10, 30, 30)

# we can backproject the 10 images to get the original volume back
reconstruction = backproject_2d_to_3d(projections, rotation_matrices)
# shape is (30, 30, 30)

```

### Multichannel volumes
```python
import torch
from scipy.stats import special_ortho_group
from torch_fourier_slice import project_3d_to_2d_multichannel, backproject_2d_to_3d_multichannel

# now we start with a multichannel 3d volume
volume = torch.rand((5, 30, 30, 30))

# and some random rotations
rotation_matrices = torch.tensor(special_ortho_group.rvs(dim=3, size=10))
# shape is (10, 3, 3)

# forward project the volume, provides 10 projection images with 5 channels each
projections = project_3d_to_2d_multichannel(volume, rotation_matrices)
# shape is (10, 5, 30, 30)

# we can backproject the 10 multichannel images to get the original multichannel volume back
reconstruction = backproject_2d_to_3d_multichannel(projections, rotation_matrices)
# shape is (5, 30, 30, 30)

# or each channel can have its own rotations
rotation_matrices = torch.tensor(special_ortho_group.rvs(dim=3, size=50))
rotation_matrices = rotation_matrices.reshape(5, 10, 3, 3)
projections = project_3d_to_2d_multichannel(volume, rotation_matrices)
# shape is (10, 5, 30, 30)
```

## Changed in 0.8.0

- `gridding_correction()` is public: the correction the real-space functions
  divide by, for code that calls the Fourier-space functions directly. Its
  `crop` option returns only the central crop of a padded box, for a
  reconstruction cropped after the inverse transform.

## Changed in 0.7.0

The Mojo kernels are now the backend of the whole package, with the same
operations in plain torch as the fallback (see [Backends](#backends)). Until 0.7.0
they were `torch_fourier_slice.experimental`. Most calls keep working, but several
changes are **breaking**:

- **The real-space functions take the active rotation** of the volume instead of
  the passive one (`project_3d_to_2d()`, `backproject_2d_to_3d()`, their
  multichannel versions and `project_2d_to_1d()`). Nothing raises, so pass `R.mT`
  to keep old results. The Fourier-space functions keep their convention. See
  [Rotation convention](#rotation-convention).
- **The Fourier-space functions take the rfft with DC at the array origin**, as
  `torch.fft.rfftn` returns it, and return it so. They used to take and return
  it fftshifted along the non-rfft dimensions. Nothing raises: an fftshifted
  volume gives wrong slices. To keep older code, `ifftshift` the inputs and
  `fftshift` the outputs along those dimensions, e.g.
  `torch.fft.ifftshift(volume_rfft, dim=(-3, -2))`.
- **`fftfreq_max` defaults to `0.5`** (the Nyquist circle or sphere). `None` keeps
  every frequency, which was the default. Pass `fftfreq_max=None` to keep older
  results: the default now leaves out the corners of slices and images.
- **Poses take one batch dimension**: rotations are `(b, 3, 3)`, and for the
  multichannel functions either that or `(c, b, 3, 3)`, one set per channel.
  Arbitrary leading dimensions raise `ValueError`. A single `(3, 3)` matrix is a
  batch of one, so it gives a `(1, h, w)` image where it used to give `(h, w)`.
- **Central lines of 2D images are posed by directions.** `project_2d_to_1d()`
  takes `(b, 2)` yx directions: the first rows of the xy 2D rotation matrices it
  used to take, reversed (`R[..., 0, :].flip(-1)`), or the last rows of
  matrices that were passed with `yx_matrices=True` (`R[..., 1, :]`).
  `extract_central_slices_rfft_2d()` is now `extract_central_lines_rfft_2d()`,
  likewise posed by directions.
- **Matrices, shifts and directions are ordered like the array axes: zyx in
  3D, yx in 2D.** The `zyx_matrices`, `zyx_shifts`, `yx_shifts`,
  `zyx_directions` and `yx_directions` options are removed; passing one raises
  a `TypeError`. They used to default to xyz/xy. xyz users: flip `R` with
  `torch.flip(R, dims=(-2, -1))` and reverse their vectors
  (`torch.flip(v, dims=(-1,))`). Callers that passed `zyx_matrices=True` etc.
  just drop the option.
- **Everything after the data and the pose is keyword-only.** New parameters
  (`shifts_3d`, `shifts_2d`) come before `fftfreq_max` and `pad_factor`, so a
  call that passed those positionally raises a `TypeError`.
- **`transform_slice_2d()` and `transform_slice_2d_multichannel()` are
  removed.** Pass `transform_matrix` to the extraction, insertion, projection or
  backprojection instead: the kernels apply it to each sample's position, so it
  costs no extra interpolation.
- **The multichannel insertion returns one weight volume per channel**,
  `(c, d, d, d // 2 + 1)`, as the poses may differ between channels.
- **The kernels compute in float32.** The Fourier-space functions return
  `complex64`. The real-space functions return the input's dtype.
- **`torch_fourier_slice.experimental`, `.slice_extraction` and
  `.slice_insertion` are gone.** Import from `torch_fourier_slice`. Importing
  them, or calling a removed function, raises an error that names the
  replacement.

Other changes:

- rfft inputs must be cubic (volumes) or square (slices), since the real width is
  taken from the height. A volume with depth != height, or an rfft whose width is
  not `h // 2 + 1`, raises `ValueError`; earlier versions assumed an even width.
- Prepare volumes with `ifftshift` before `rfftn`, which matters for odd sizes:
  `rfftn(ifftshift(vol))`.
- Slices at the edges of the box are no longer dropped by float32 rounding, and
  insertion keeps the even-size Nyquist sample.
- Insertion is now the exact adjoint of extraction as a map between real arrays.
  For even sizes the kx = n/2 plane of the volume gets the same Friedel mirror
  writes as kx = 0, and the two copies of each pair on an input's kx = n/2 column
  count half each. Input samples that are their own mirror (DC and the Nyquist
  corners) count half, so an untilted slice gets weight 1 everywhere, where DC and
  the Nyquist corners used to get 2. Reconstructions divided by the weights only
  change at the outermost frequencies.
- `project_2d_to_1d(..., fftfreq_max=...)` no longer raises.
- `backproject_2d_to_3d_multichannel()` applied its gridding correction along
  the channel axis as well, which scaled the channels differently (by up to 46%
  for three channels). Each channel now equals the single-channel
  backprojection of its images.
- Results with a `transform_matrix` that is not diagonal differ from those of
  `transform_slice_2d()` by several percent. `transform_slice_2d()` resampled the
  extracted half-slice without its Friedel mates; the kernels apply the matrix
  to each sample position in the volume.
- Insertion on the Mojo backend is reproducible to float32 rounding from run to
  run, not bit for bit.

New:

- Backend selection: `set_backend()`, `use_backend()`, `get_backend()` and the
  `TORCH_FOURIER_SLICE_BACKEND` environment variable. See [Backends](#backends).
- Central lines of 3D volumes: `extract_central_lines_rfft_3d()` and
  `insert_central_lines_rfft_3d()`, posed by directions. Line insertion for 2D
  images: `insert_central_lines_rfft_2d()`.
- 2D and 3D shifts (`shifts_2d`, `shifts_3d`), applied inside the kernels, and
  cubic interpolation (`interpolation="cubic"`).
- Gradients with respect to the poses, the shifts, the insertion weights and
  the extraction's `transform_matrix`, from dedicated backward kernels.
- Insertion takes per-sample `weights`.

Dependencies: `mojo` and `max` are installed with the package on Linux and Apple
Silicon macOS, the platforms with wheels (see [Installation](#installation)).
`teamtomo-mojo-utils` (builds and loads the kernels, and explains a fallback to
torch) is installed everywhere.
`numpy`, `einops` and `torch-image-interpolation` are no longer needed.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
