# torch-fourier-slice

[![License](https://img.shields.io/pypi/l/torch-fourier-slice.svg?color=green)](https://github.com/teamtomo/torch-fourier-slice/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-fourier-slice.svg?color=green)](https://pypi.org/project/torch-fourier-slice)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-fourier-slice.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/torch-fourier-slice/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/torch-fourier-slice/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/torch-fourier-slice/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/torch-fourier-slice)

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

The compute kernels are written in [Mojo](https://www.modular.com/mojo) and run on the CPU or on a GPU, following the input tensor's device. Importing the package builds them, once per machine. Where they can't be built or loaded, every function falls back to `torch_fourier_slice.reference`, the same API in plain torch. `torch_fourier_slice.mojo_kernels_available()` says which one is in use.

## Rotation convention

The two layers interpret a rotation matrix `R` in opposite directions.

* **Real-space functions** (`project_3d_to_2d()`, `backproject_2d_to_3d()`, their
  multichannel versions and `project_2d_to_1d()`) take an **active** rotation. The projection is
  of the volume rotated by `R`, viewed along z (or along y for `project_2d_to_1d`).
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

Matrices left-multiply column vectors containing xyz coordinates (zyx with
`zyx_matrices=True`). If you
build `R` from ZYZ Euler angles, e.g. with
`scipy.spatial.transform.Rotation.from_euler("ZYZ", (phi, theta, psi))`, then
`R.T` corresponds to `("ZYZ", (-psi, -theta, -phi))`.

Central lines are posed by a direction instead: `project_2d_to_1d()` projects
along the direction, and the Fourier-space line functions take the line's
direction in frequency space. Directions are xy (or yx with `yx_directions=True`)
unit vectors.

> **Changed in 0.7.0:** the real-space functions used to take the passive rotation,
> the same as the Fourier-space functions. To keep results from older code, pass
> `R.mT` (the transpose) to the real-space functions.

## Installation

```bash
pip install torch-fourier-slice
```

On Linux and Apple Silicon macOS this installs Mojo (`mojo` and `max`) for the
kernels. Elsewhere the torch reference runs.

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

The Mojo kernels are now the backend of the whole package, with the same API in
plain torch as the fallback (`torch_fourier_slice.reference`). Until 0.8.0 they
were `torch_fourier_slice.experimental`, which stays as another name for the
package. Most calls keep working, but several changes are **breaking**:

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
  takes `(b, 2)` directions, the first rows of the 2D rotation matrices it used
  to take. `extract_central_slices_rfft_2d()` is now
  `extract_central_lines_rfft_2d()`, likewise posed by directions.
- **`transform_slice_2d()` and `transform_slice_2d_multichannel()` are
  removed.** Pass `transform_matrix` to the extraction, insertion, projection or
  backprojection instead: the kernels apply it to each sample's position, so it
  costs no extra interpolation.
- **The multichannel insertion returns one weight volume per channel**,
  `(c, d, d, d // 2 + 1)`, as the poses may differ between channels.
- **The kernels compute in float32.** The Fourier-space functions return
  `complex64`. The real-space functions return the input's dtype.
- **The submodules are gone**: `torch_fourier_slice.slice_extraction`,
  `.slice_insertion`, `.project` and `.backproject`. Import from
  `torch_fourier_slice`.

New:

- Central lines of 3D volumes: `extract_central_lines_rfft_3d()` and
  `insert_central_lines_rfft_3d()`, posed by directions. Line insertion for 2D
  images: `insert_central_lines_rfft_2d()`.
- 2D and 3D shifts (`shifts_2d`, `shifts_3d`), applied inside the kernels, and
  cubic interpolation (`interpolation="cubic"`).
- Gradients with respect to the poses, the shifts and the insertion weights,
  from dedicated backward kernels.
- Insertion takes per-sample `weights`.

Dependencies: `mojo` and `max` are installed with the package on Linux and Apple
Silicon macOS, the platforms with wheels. `numpy`, `einops` and
`torch-image-interpolation` are no longer needed.

## Changed in 0.7.0

- **Breaking:** the real-space functions (`project_3d_to_2d()`,
  `backproject_2d_to_3d()`, their multichannel versions, `project_2d_to_1d()` and
  the experimental real-space functions) take the active rotation of the volume
  instead of the passive one. Nothing raises, so pass `R.mT` to keep old results.
  The Fourier-space functions are unchanged. See
  [Rotation convention](#rotation-convention).
- rfft inputs must be cubic (volumes) or square (slices), since the real width is
  taken from the height. A volume with depth != height, or an rfft whose width is
  not `h // 2 + 1`, raises `ValueError`; earlier versions assumed an even width.
- Prepare volumes with `ifftshift` before `rfftn` (as in the docstrings), which
  matters for odd sizes: `fftshift(rfftn(ifftshift(vol)), dim=(-3, -2))`.
- Slices at the edges of the box are no longer dropped by float32 rounding, and
  insertion keeps the even-size Nyquist sample.
- Insertion is now the exact adjoint of extraction as a map between real arrays,
  in both backends. For even sizes the kx = n/2 plane of the volume gets the same
  Friedel mirror writes as kx = 0, and the two copies of each pair on an input's
  kx = n/2 column count half each. Input samples that are their own mirror (DC and
  the Nyquist corners) count half, so an untilted slice gets weight 1 everywhere,
  where DC and the Nyquist corners used to get 2. Reconstructions divided by the
  weights only change at the outermost frequencies. The experimental backend also
  keeps the even-size Nyquist sample on the input's x = 0 line, which it dropped.
- `project_2d_to_1d(..., fftfreq_max=...)` no longer raises.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
