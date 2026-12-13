# torch-so3

[![License](https://img.shields.io/pypi/l/torch-so3.svg?color=green)](https://github.com/teamtomo/torch-so3/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-so3.svg?color=green)](https://pypi.org/project/torch-so3)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-so3.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/torch-so3/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/torch-so3/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/torch-so3/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/torch-so3)

Generate uniform sets of proper Euler angles (ZYZ format) over the SO(3) group using PyTorch.
Note that Euler angles are returned in the order of $(\phi, \theta, \psi)$.

## Examples

See the `/examples` directory for brief notebooks outlining the usage of the package.

## Installation

Install via pip
```zsh
pip install torch-so3
```

Install via source by first cloning the repository then running.
```zsh
git clone https://github.com/teamtomo/torch-so3.git
cd torch-so3
pip install -e .
```
And for development and testing use
```zsh
pip install -e ".[dev,test]"
```

For those contributing make sure to run tests before, and to adhere to the pre-commit hooks.
```zsh
python -m pytest
pre-commit run
```

## Usage

A basic example of generating uniform Euler angles in 4.0 and 6.0 degree increments across the entire SO(3) group is shown below.

```python
from torch_so3 import get_uniform_euler_angles

angles = get_uniform_euler_angles(
    psi_step=4.0,  # units of degrees
    theta_step=6.0,
)
angles.shape  # (103320, 3)
```

### Point groups and symmetry-aware rotation distance

`point_group_operators` returns the `(N, 3, 3)` rotation matrices of a point group (identity first), acting on zyx column vectors.
Supported symbols are `C1`, `Cn`, `Dn`, `T`, `O` and the icosahedral settings `I1`-`I4` (RELION's settings; `I1` is SciPy's `I`, `I2` is RELION's default `I`).
Bare `I` raises an error because the icosahedral setting is ambiguous.

`symmetric_geodesic_distance` gives the angle (radians) between two rotations modulo the group, `min_S angle(R1^T R2 S)`.
Operators right-multiply poses: `R @ S` places the same density as `R`.

```python
import torch
from torch_so3 import point_group_operators, symmetric_geodesic_distance

ops = point_group_operators("D7")  # (14, 3, 3)
R = point_group_operators("O")[5]  # any rotation matrix acting on zyx vectors
symmetric_geodesic_distance(R, R @ ops[3], ops)  # ~0 radians
```

### Worst-case angular error of a grid

An exhaustive search over a set of rotations can only be as close to the true rotation as the nearest member of the set.
`worst_case_angular_error` measures the largest such distance over all rotations, in degrees, for any `(..., 3, 3)` rotation matrices (this is the set's covering radius).
For a uniform grid it is close to the angular step, not half of it:

| `theta_step` = `psi_step` | rotations | worst-case error |
| ---: | ---: | ---: |
| 30° | 552 | 23.92° |
| 15° | 4,416 | 12.45° |
| 10° | 14,832 | 8.42° |
| 7.5° | 35,136 | 6.36° |
| 5° | 118,944 | 4.27° |
| 3° | 550,320 | 2.58° |

`uniform_grid_with_max_error` returns the smallest uniform grid whose worst-case error is at most a target, down to about 2°, as rotation matrices acting on zyx column vectors.

```python
from torch_so3 import uniform_grid_with_max_error, worst_case_angular_error

grid = uniform_grid_with_max_error(10.0)  # every rotation is within 10 degrees
grid.shape  # (9176, 3, 3)
worst_case_angular_error(grid)  # 9.99
```

### Viewing-direction density on the H3 grid

`torch_so3.h3` bins the viewing directions of poses on the [H3](https://h3geo.org) equal-area hexagonal grid of the sphere (resolutions 0-5, ~20° down to ~0.17° cells) and gives each cell's density relative to uniform: its share of the directions divided by its share of the sphere's area, so a uniform set of directions is 1 everywhere.
A pose is a zyx rotation matrix `R` as in `torch-fourier-slice` (the image is the volume rotated by `R`, projected along z), so its viewing direction is `R.T @ (1, 0, 0) == R[0, :]`.

```python
from torch_so3 import point_group_operators
from torch_so3.h3 import hemisphere_density, viewing_direction_density

ops = point_group_operators("D7")
cells, density = viewing_direction_density(R, resolution=2, symmetry_operators=ops)

# the same density on a polar grid over the upper hemisphere, with the lower
# hemisphere folded onto it, ready for PolarAxes.pcolormesh
azimuth_edges, polar_edges, grid = hemisphere_density(cells, density, resolution=2)
```

The building blocks are also public: `viewing_directions`, `directions_to_cells`, `cells_to_directions`, `count_directions`, `density_relative_to_uniform`, `lookup_cell_values` and `hemisphere_grid`.
`teamtomo-orientation-distribution` plots this density.
