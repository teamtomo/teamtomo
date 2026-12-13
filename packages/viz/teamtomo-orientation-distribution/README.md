# teamtomo-orientation-distribution

[![License](https://img.shields.io/pypi/l/teamtomo-orientation-distribution.svg?color=green)](https://github.com/teamtomo/teamtomo/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/teamtomo-orientation-distribution.svg?color=green)](https://pypi.org/project/teamtomo-orientation-distribution)
[![Python Version](https://img.shields.io/pypi/pyversions/teamtomo-orientation-distribution.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Plot the distribution of viewing directions of a set of particle poses.

One function: rotation matrices in, a matplotlib figure out. Each pose's viewing
direction (with its symmetry mates, optionally) is binned on an
[H3](https://h3geo.org) equal-area hexagonal grid of the sphere and drawn as
density relative to a uniform distribution on polar axes over the upper
hemisphere.

This package only draws. The binning and density are computed by
[`torch_so3.h3`](../../primitives/torch-so3/README.md#viewing-direction-density-on-the-h3-grid),
and the symmetry operators come from `torch_so3.point_group_operators`; use
those directly for the numbers without a plot.

## Usage

Build `(..., 3, 3)` zyx rotation matrices `R` however you like, then:

```python
from teamtomo_orientation_distribution import plot_orientation_distribution

fig, ax = plot_orientation_distribution(R, resolution=2, symmetry="D7")
fig.savefig("orientation_distribution.png", dpi=150)
```

Options: `colormap` (a matplotlib colormap or its name), `vmax` (top of the colour scale; the data maximum by
default), `colorbar`, `figsize`, `fold_antipodal` and `ax`. Pass `ax` to draw
into an existing figure, e.g. side by side:

```python
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(6, 3), layout="constrained")
plot_orientation_distribution(R, ax=left)
plot_orientation_distribution(R, symmetry="D7", ax=right)
```

Polar axes are drawn into as they are; other axes are replaced by polar axes in
the same place. The function never saves and never selects a matplotlib backend.

`resolution` is the H3 resolution:

| resolution | cells     | cell spacing |
|-----------:|----------:|-------------:|
| 0          | 122       | ~20°         |
| 1          | 842       | ~7.5°        |
| 2          | 5,882     | ~3°          |
| 3          | 41,162    | ~1°          |
| 4          | 288,122   | ~0.4°        |
| 5          | 2,016,842 | ~0.17°       |

## Conventions

- **Poses** are 3x3 rotation matrices `R` acting on zyx column vectors, as in
  `torch-fourier-slice`: the particle image is a projection along z of the volume
  rotated by `R`. A matrix acting on xyz vectors becomes one acting on zyx
  vectors with `R[..., ::-1, ::-1]`.
- **Viewing direction**: the direction in the (unrotated) volume that is projected
  along, `R.T @ (1, 0, 0) = R[0, :]` (zyx).
- **The plot**: the radius is the viewing direction's angle from the volume's z
  axis (centre: top views; rim at 90°: side views) and the angle its azimuth,
  counter-clockwise from x towards y.
- **Density relative to uniform**: each H3 cell's share of the directions
  divided by its share of the sphere's area. A uniform set of directions is 1
  everywhere; 2 means twice the uniform share, 0 means no views.
- **Folding** (`fold_antipodal=True`, the default): a projection along `-d` is
  the mirror image of the projection along `d`, so a direction in the lower
  hemisphere is shown at its opposite. Binning is on the whole sphere and each
  point shows the mean density at `d` and `-d`, so uniform stays 1.
- **Symmetry**: pose `R` of a symmetric volume is equivalent to `R @ S` for each
  point-group operator `S`. `symmetry` takes the symbols of
  `torch_so3.point_group_operators` (`Cn`, `Dn`, `T`, `O`, `I1`-`I4`; bare `I`
  is rejected as ambiguous), whose docstring gives each group's frame.

### Matrices from RELION or cryoSPARC

These are not part of the package, but give poses whose viewing direction is the
program's own projection direction:

- **RELION** `(rot, tilt, psi)`: RELION's matrix (`Euler_angles2matrix`, xyz,
  volume to image coordinates) is
  `A = Rotation.from_euler("ZYZ", [rot, tilt, psi], degrees=True).as_matrix().T`,
  and the pose is `A[::-1, ::-1]`.
- **cryoSPARC** `alignments3D/pose` (xyz rotation vector, radians): RELION's
  matrix of the same pose is `A = Rotation.from_rotvec(pose).as_matrix().T`, as in
  pyem's `csparc2star.py`; the pose is `A[::-1, ::-1]`. Do not reverse the
  rotation vector's components.
