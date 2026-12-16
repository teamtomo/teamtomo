# torch-image-interpolation

[![License](https://img.shields.io/pypi/l/torch-image-interpolation.svg?color=green)](https://github.com/teamtomo/torch-image-interpolation/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-image-interpolation.svg?color=green)](https://pypi.org/project/torch-image-interpolation)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-image-interpolation.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/torch-image-interpolation/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/torch-image-interpolation/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/torch-image-interpolation/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/torch-image-interpolation)

1D/2D/3D image interpolation routines in PyTorch.

## Why?

This package provides a simple, consistent API for

- sampling values from 1D/2D/3D images (`sample_image_1d()`/`sample_image_2d()`/`sample_image_3d()`)
- inserting values into 2D/3D images (`insert_into_image_1d()`/`insert_into_image_2d()`/`insert_into_image_3d()`)
- resampling 2D frames through smooth, spline-parameterised shift fields, e.g. to
  correct the motion in a movie (`apply_deformation_field()`)

Operations are differentiable, multichannel data and complex valued images are supported.

Two interchangeable backends implement the operations (see [Backends](#backends)):
the pure-PyTorch reference built on
[`torch.nn.functional.grid_sample`](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html)
/ `index_put_`, and fused [Mojo](https://www.modular.com/mojo) kernels.

# Installation

```shell
pip install torch-image-interpolation
```

On Linux (x86-64 and aarch64, glibc 2.34 or newer, e.g. Ubuntu 22.04, Debian 12,
RHEL 9) and Apple Silicon macOS 15 or newer, this installs the Mojo compiler and
runtime (`mojo` and `max`, about 1 GB) for the Mojo kernels. On Windows and Intel
macOS they are not installed and the reference backend runs, with a
`MojoFallbackWarning` that says what, if anything, gets you the kernels there.

`mojo` and `max` have no wheels for Linux with an older glibc (RHEL / Rocky 8,
Ubuntu 20.04), and pip then cannot install this package with its dependencies.
Install it without them, and its other dependencies yourself:

```shell
pip install --no-deps torch-image-interpolation teamtomo-mojo-utils
pip install torch numpy einops
```

The reference backend then runs. To use the kernels there, run in a container
with a newer glibc, which can still use the GPU. On a Rocky Linux 8 A100 cluster
this works with Apptainer (Docker: `docker run --gpus all -it gcc:13`):

```shell
apptainer exec --nv docker://gcc:13 bash  # Debian 12, glibc 2.36; bring your own Python
# or docker://python:3.12-bookworm, the same base with Python 3.12
pip install torch-image-interpolation
```

On macOS the GPU kernels are compiled with Apple's Metal Toolchain, which Xcode
26 and newer download separately:

```shell
xcodebuild -downloadComponent MetalToolchain
```

Without it the CPU kernels still run, and tensors on `mps` use the PyTorch
backend, with a `MojoFallbackWarning`.

# Backends

Two backends implement the operations and give the same results to float32
rounding:

* **`reference`**: the PyTorch implementation, built on
  [`torch.nn.functional.grid_sample`](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html)
  and `index_put_`. Always available. Up to 0.6.0 it was called `torch`, which
  still works but warns a `DeprecationWarning`.
* **`mojo`**: fused [Mojo](https://www.modular.com/mojo) kernels, multithreaded
  on the CPU and one thread per sample on a GPU: CUDA (any device index) or
  Apple's `mps`. They take `float32` and `complex64` images.

The default, `auto`, uses the Mojo kernels whenever they can serve a call and
the reference backend otherwise. That is the case:

* for inputs the kernels don't take: other dtypes, inputs of `torch.func`
  transforms or forward-mode autodiff, lazily conjugated images, and anything
  the reference backend would reject, which it then rejects as before;
* on a GPU while `torch.use_deterministic_algorithms(True)` is set, for
  insertion, for the image gradient of a sample and for the gradients of
  `apply_deformation_field`;
* where `mojo` isn't installed;
* when the kernels fail to build or load;
* in a process forked after the kernels were loaded. The
  Mojo runtime's threads don't survive `fork()`. Start workers with the `spawn`
  method, e.g. `DataLoader(..., multiprocessing_context="spawn")`, to use the
  kernels in them. A worker forked before the parent's first sampling or
  insertion call is fine.

When `auto` falls back, every function keeps working, and a
`MojoFallbackWarning` says so, once per process (per reason for single calls):
what happened, the cause, and a fix that works on your platform. For example,
on Linux with a glibc older than 2.34 it explains how to run in a container
that has the Mojo kernels. Two environment variables change this, for every
TeamTomo package with Mojo kernels:

```shell
export TEAMTOMO_MOJO_QUIET=1   # no fallback warnings
export TEAMTOMO_MOJO_STRICT=1  # raise MojoFallbackError instead of falling back
```

The warnings about single calls (e.g. a `float64` input) are
`MojoSlowCallWarning`s, a kind of `MojoFallbackWarning`, so you can filter them
on their own, e.g. `warnings.simplefilter("ignore", tii.MojoSlowCallWarning)`.

```python
import torch_image_interpolation as tii

tii.mojo_available("cpu")  # True if the CPU kernels built and loaded
tii.set_backend("reference")  # "auto" (default), "mojo" or "reference", process-wide
with tii.use_backend("mojo"):  # for this block and thread; raises instead of falling back
    ...
```

The `TORCH_IMAGE_INTERPOLATION_BACKEND` environment variable sets the default.

The kernels are compiled the first time they are needed, which takes about 15
seconds each for the CPU and the GPU kernels, once per machine and environment.
The builds are cached in `__mojocache__` next to the package's Mojo sources, or
in `~/.cache/teamtomo-mojo` when those are read-only. Set
`TEAMTOMO_MOJO_CACHE_DIR` to keep them elsewhere. A build is specific to the CPU
model, the GPU, the Mojo version and the Python environment; machines that
share an environment each get their own.

The backends differ in two corner cases. The gradient with respect to a
coordinate that is exactly an integer is one-sided on the Mojo backend, where
the reference backend gives zero for linear insertion. Nearest-neighbour sampling
of a coordinate exactly halfway between two pixels may pick the other one.

The kernels provide first derivatives, and raise when asked for a second one.
For higher-order derivatives use the reference backend.

The CPU kernels use at most `torch.get_num_threads()` threads, and fewer for
small inputs: up to about 8,000 samples run on the calling thread.

Insertion on a GPU with the Mojo backend sums in a different order from run to
run, so its results are reproducible to float32 rounding, not bit for bit. On the
CPU they are reproducible bit for bit.

Insertion raises a `ValueError` for an interpolation mode it doesn't have (e.g.
`"bilinear"` for a 3D image) on both backends. It used to return the image
unchanged.

## Location of backend implementations

Each public function checks its arguments, then asks `should_use_mojo` (in
`_mojo_backend/_api.py`) whether the Mojo kernels can take the call. If they
can, it returns their result; otherwise the rest of the function body is the
relegated to the reference backend, which should work on most platforms.
Paths are relative to `src/torch_image_interpolation/`.

| Function | reference backend | Mojo backend: Python entry → per-sample op |
| --- | --- | --- |
| `sample_image_1d` | `image_interpolation_1d.py`: the function body (`grid_sample`) | `_mojo_backend/_api.py`: `sample_image` → `_mojo/_interp.mojo`: `_sample_one` |
| `sample_image_2d` | `image_interpolation_2d.py`: the function body (`grid_sample`) | `_mojo_backend/_api.py`: `sample_image` → `_mojo/_interp.mojo`: `_sample_one` |
| `sample_image_3d` | `image_interpolation_3d.py`: the function body (`grid_sample`) | `_mojo_backend/_api.py`: `sample_image` → `_mojo/_interp.mojo`: `_sample_one` |
| `insert_into_image_1d` | `image_interpolation_1d.py`: `_insert_nearest_1d`, `_insert_linear_1d` (`index_put_`) | `_mojo_backend/_api.py`: `insert_into_image` → `_mojo/_interp.mojo`: `_insert_one` |
| `insert_into_image_2d` | `image_interpolation_2d.py`: `_insert_nearest_2d`, `_insert_linear_2d` (`index_put_`) | `_mojo_backend/_api.py`: `insert_into_image` → `_mojo/_interp.mojo`: `_insert_one` |
| `insert_into_image_3d` | `image_interpolation_3d.py`: `_insert_nearest_3d`, `_insert_linear_3d` (`index_put_`) | `_mojo_backend/_api.py`: `insert_into_image` → `_mojo/_interp.mojo`: `_insert_one` |
| `apply_deformation_field` | `deformation.py`: `_apply_torch` (`sample_image_2d`) | `_mojo_backend/_ops.py`: `apply_deformation_field` → `_mojo/_deform.mojo`: `deform_row_cpu`, `deform_kernel` (gradients in `_mojo/_deform_grad.mojo`) |

On the Mojo backend the entry points wrap the kernels in `autograd.Function`s
(`_mojo_backend/_autograd.py`), which launch the CPU loop
(`_mojo/image_interpolation_cpu.mojo`) or a GPU kernel (`_mojo/_device.mojo`).
Both run the per-sample op in the table, and its gradients
(`_sample_backward_impl`, `_insert_backward_impl`), which are in
`_mojo/_interp.mojo` too. The reference backend gets its gradients from autograd.

# Usage

## Coordinate System

This library uses an array-like coordinate system where coordinate values span from `0`
to `dim_size - 1` for each dimension.
Fractional coordinates are supported and values are interpolated appropriately.

### 1D Images

For 1D images (vectors) with shape `(w, )` or `(c, w)`
coordinates are a `(...)` array of coordinates in the `w` dimension.

For example, in a `(28, )` image, valid coordinates range from `0` to `27`.

### 2D Images

For 2D images with shape `(h, w)` or `(c, h, w)`:

Coordinates are ordered as `[y, x]` where:

- `y` is the position in the height dimension (first dimension of shape)
- `x` is the position in the width dimension (second dimension of shape)

For example, in a `(28, 28)` image, valid coordinates range from `[0, 0]` to `[27, 27]`

### 3D Images

For 3D images with shape `(d, h, w)` or `(c, d, h, w)`:

Coordinates are ordered as `[z, y, x]` where:

- `z` is the position in the depth dimension (first dimension of shape)
- `y` is the position in the height dimension (second dimension of shape)
- `x` is the position in the width dimension (third dimension of shape)

For example, in a `(28, 28, 28)` volume, valid coordinates range from `[0, 0, 0]` to
`[27, 27, 27]`.

## Sample from image

```python
import torch
import numpy as np
from torch_image_interpolation import sample_image_2d

# example (h, w) image
image = torch.rand((28, 28))

# make an arbitrary stack (..., 2) of 2d coords
coords = torch.tensor(np.random.uniform(low=0, high=27, size=(6, 7, 8, 2))).float()

# sampling returns a (6, 7, 8) array of samples
# using bilinear interpolation (the default)
sample_bilinear = sample_image_2d(image=image, coordinates=coords, interpolation='bilinear')

# or a different interpolation mode...
samples_nearest = sample_image_2d(image=image, coordinates=coords, interpolation='nearest')
samples_bicubic = sample_image_2d(image=image, coordinates=coords, interpolation='bicubic')
```

The API is identical for 1D (`w`) or 3D `(d, h, w)` images but takes `(...)` or `(..., 3)` arrays of
coordinates respectively.

Sampling is supported for multichannel images in 1D `(c, w)`, 2D `(c, h, w)` and 3D `(c, d, h, w)`.
Sampling multichannel images returns `(..., c)` arrays of values.

## Insert into image

```python
import torch
import numpy as np
from torch_image_interpolation import insert_into_image_2d

# example (h, w) image
image = torch.zeros((28, 28))

# make an arbitrary stack (..., 2) of 2d coords
coords = torch.tensor(np.random.uniform(low=0, high=27, size=(3, 4, 2)))

# generate random values to place at coords
values = torch.rand(size=(3, 4))

# insert values into the image with bilinear interpolation (the default)
image_bilinear, weights_bilinear = insert_into_image_2d(
    values, image=image, coordinates=coords, interpolation='bilinear'
)

# you can specify a different interpolation mode
image_nearest, weights_nearest = insert_into_image_2d(
    values, image=image, coordinates=coords, interpolation='nearest'
)
```

The API is identical for 1D `(w, )` and 3D `(d, h, w)` images but requires `(...)` and (..., 3)` arrays of
coordinates respectively.

Insertion is supported for multichannel images in 1D `(c, w)`, 2D `(c, h, w)` and 3D `(c, d, h, w)`.
Inserting into multichannel images requires `(..., c)` arrays of values.

## Apply a deformation field

`apply_deformation_field` resamples `(t, h, w)` frames at their pixel positions
plus a smooth shift field, given per frame as `(2, nh, nw)` cubic spline control
points of the `(y, x)` shift in pixels. Pixel `(y, x)` of output frame `i` is
frame `i` sampled at `(y, x) + shift_i(y, x)`, zero outside the frame.

```python
import torch
from torch_image_interpolation import apply_deformation_field

frames = torch.rand((40, 4096, 4096))
shifts = torch.randn((40, 2, 5, 5))  # (t, yx, nh, nw) control points, pixels

corrected = apply_deformation_field(frames, shifts)  # (40, 4096, 4096)
total = apply_deformation_field(frames, shifts, output="sum")  # (4096, 4096)
```

It works with autograd like any torch operation, for the frames and the shifts:

```python
shifts.requires_grad_()
total = apply_deformation_field(frames, shifts, output="sum")
loss = -total.var()  # e.g. sharpen the sum
loss.backward()
shifts.grad  # (40, 2, 5, 5)
```

The spline (`spline="catmull_rom"` or `"bspline"`) is torch-cubic-spline-grids'.
The control points span the frame, the first on pixel `(0, 0)` and the last on
`(h - 1, w - 1)`. They are not prefiltered: a B-spline smooths them and a
Catmull-Rom spline passes through them. Each axis is extended past its ends
linearly. Frames are sampled with `sample_image_2d`, bicubic by default
(`interpolation="bilinear"` is the other option).

On the Mojo backend one kernel evaluates the field exactly at each pixel and
samples every frame there. The kernel writes the frames or accumulates their
sum, without ever storing the field. On an M4 Pro, 40 frames of
4096 x 4096 take 59 ms on MPS (45 ms for the sum alone) and 0.46 s on the CPU,
with bicubic sampling. The GPU kernel takes fields of up to 129 control points
along x and leaves finer ones to the reference backend, with a warning.

The Mojo backend's gradients are kernels too. They keep nothing per pixel for the
backward pass, where PyTorch keeps every frame's sampling positions, and are
differentiable once (use the reference backend for higher orders).

## Similar packages

- <https://github.com/balbasty/torch-interpol>
