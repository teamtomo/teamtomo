# teamtomo-orientation-distribution

[![License](https://img.shields.io/pypi/l/teamtomo-orientation-distribution.svg?color=green)](https://github.com/teamtomo/teamtomo/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/teamtomo-orientation-distribution.svg?color=green)](https://pypi.org/project/teamtomo-orientation-distribution)
[![Python Version](https://img.shields.io/pypi/pyversions/teamtomo-orientation-distribution.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Plot the distribution of viewing directions of a set of particle poses.

Rotation matrices go in; viewing directions, symmetry expansion, binned density,
a hemisphere image and a matplotlib figure come out. Each particle's viewing
direction (with its symmetry mates, optionally) is binned on an
[H3](https://h3geo.org) equal-area hexagonal grid of the sphere and drawn as
density relative to a uniform distribution (1 = uniform) on the upper hemisphere:
the radius is the angle from the volume's z axis (0-90°) and the angle is the
azimuth from x towards y.

The package reads no files and has no command line tool: it is plotting
infrastructure to call from your own code.

## Usage

Build `(..., 3, 3)` zyx rotation matrices however you like, then plot them:

```python
import matplotlib

matplotlib.use("Agg")  # your choice: the library never selects a backend

from scipy.spatial.transform import Rotation
import teamtomo_orientation_distribution as tod

poses = Rotation.random(10_000).as_matrix()[..., ::-1, ::-1]  # xyz -> zyx
image = tod.orientation_distribution_image(poses, resolution=2, symmetry="C2")
fig, image_ax, polar_ax = tod.plot_orientation_distribution(
    image, colormap="cmocean:thermal", vmax=3, output_file="orientation_distribution.png"
)
```

`plot_orientation_distribution` returns the figure and its axes and saves only
when given `output_file`. `colormap` takes any name from the
[cmap catalog](https://cmap-docs.readthedocs.io/en/stable/catalog/) or a matplotlib
colormap.

`orientation_distribution_image` chains four steps that are public on their own:

```python
directions = tod.viewing_directions(tod.expand_symmetry(poses, "D2"))  # (n, 4, 3)
cells, counts = tod.bin_directions(directions, resolution=2)
density = tod.counts_to_density(cells, counts)
image = tod.hemisphere_image(cells, density, resolution=2, sidelength=1024)
```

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
- **The plot** is an azimuthal equidistant projection of the upper (+z)
  hemisphere seen from +z: the radius is the viewing direction's angle from z
  (centre: top views; rim at 90°: side views) and the angle its azimuth,
  counter-clockwise from +x.
- **Density** is each cell's share of the directions divided by its share of the
  sphere's area, so a uniform distribution is 1 everywhere.
- **Folding**: a projection along `-d` is the mirror image of the projection
  along `d`, so a direction in the lower hemisphere is shown at its opposite.
  Binning is on the whole sphere, and each pixel shows the mean of the densities
  of the cells at `d` and `-d`, so a uniform distribution is still 1 everywhere.
- **Symmetry**: pose `R` of a symmetric volume is equivalent to `R @ S` for each
  point-group operator `S`, with viewing direction `S.T @ d`. `Cn` and `Dn` have
  the n-fold axis along z and `Dn` a 2-fold along x, as in RELION. `T`, `O` and
  `I` use scipy's orientation (`Rotation.create_group`), which need not match
  RELION's settings.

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
