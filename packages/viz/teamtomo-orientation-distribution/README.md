# teamtomo-orientation-distribution

[![License](https://img.shields.io/pypi/l/teamtomo-orientation-distribution.svg?color=green)](https://github.com/teamtomo/teamtomo/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/teamtomo-orientation-distribution.svg?color=green)](https://pypi.org/project/teamtomo-orientation-distribution)
[![Python Version](https://img.shields.io/pypi/pyversions/teamtomo-orientation-distribution.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Plot the distribution of viewing directions in a cryo-EM particle set.

Each particle's viewing direction (with its symmetry mates, optionally) is binned
on an [H3](https://h3geo.org) equal-area hexagonal grid of the sphere and drawn as
density relative to a uniform distribution (1 = uniform) on the upper hemisphere:
tilt is the radius (0-90°) and rot the angle.

## Command line

```bash
teamtomo-orientation-distribution \
    --star-file run_data.star \
    --grid-resolution 2 \
    --symmetry C1 \
    --colormap cmocean:thermal \
    --vmax 3 \
    -o orientation_distribution.png
```

Use `--cs-file particles.cs` instead of `--star-file` for a cryoSPARC particle file.
`--grid-resolution` is the H3 resolution:

| resolution | cells     | cell spacing |
|-----------:|----------:|-------------:|
| 0          | 122       | ~20°         |
| 1          | 842       | ~7.5°        |
| 2          | 5,882     | ~3°          |
| 3          | 41,162    | ~1°          |
| 4          | 288,122   | ~0.4°        |
| 5          | 2,016,842 | ~0.17°       |

`--colormap` takes any name from the [cmap catalog](https://cmap-docs.readthedocs.io/en/stable/catalog/).

## Python

```python
import teamtomo_orientation_distribution as tod

poses = tod.read_relion_poses("run_data.star")  # (n, 3, 3) zyx rotation matrices
image = tod.orientation_distribution_image(poses, resolution=2, symmetry="C1")
fig, image_ax, polar_ax = tod.plot_orientation_distribution(
    image, colormap="cmocean:thermal", vmax=3, output_file="orientation_distribution.png"
)
```

The steps are separate functions too:

```python
directions = tod.viewing_directions(tod.expand_symmetry(poses, "D2"))  # (n, 4, 3) zyx
cells, counts = tod.bin_directions(directions, resolution=2)
density = tod.counts_to_density(cells, counts)
image = tod.hemisphere_image(cells, density, resolution=2, sidelength=1024)
```

Poses can come from anywhere as zyx rotation matrices, or from RELION angles
(`relion_euler_to_rotation_matrix(rot, tilt, psi)`) or cryoSPARC rotation vectors
(`cryosparc_pose_to_rotation_matrix(pose)`). The library never selects a
matplotlib backend; the command line tool uses Agg.

## Conventions

- **Poses** are 3x3 rotation matrices `R` acting on zyx column vectors, as in
  `torch-fourier-slice`: the particle image is a projection along z of the volume
  rotated by `R`.
- **Viewing direction**: the direction in the (unrotated) volume that is projected
  along, `R.T @ (1, 0, 0) = R[0, :]` (zyx).
- **RELION**: `(rot, tilt, psi)` are ZYZ Euler angles in degrees, and RELION's
  matrix `A = Rzyz(rot, tilt, psi).T` (xyz) maps volume to image coordinates. The
  pose is `A` reordered to zyx (`A[::-1, ::-1]`). The viewing direction is
  RELION's projection direction, `(sin(tilt) cos(rot), sin(tilt) sin(rot), cos(tilt))`
  in xyz: tilt is the angle from the volume's z axis and rot the azimuth from x
  towards y. psi spins the image in plane and does not move the viewing direction.
- **cryoSPARC**: `alignments3D/pose` is an xyz rotation vector (radians). RELION's
  matrix of the same pose is `Rotation.from_rotvec(pose).as_matrix().T`, as in
  pyem's `csparc2star.py`. The rotation vector's components are not reordered.
- **The plot** is an azimuthal equidistant projection of the upper (+z)
  hemisphere seen from +z: the centre is tilt 0 (top views), the rim tilt 90°
  (side views), and the angle is rot, counter-clockwise from +x.
- **Folding**: a projection along `-d` is the mirror image of the projection
  along `d`, so a direction with tilt > 90° is shown at its opposite
  (`180° - tilt`, `rot + 180°`). Each pixel shows the mean of the densities of
  the cells at `d` and `-d` (binning is on the whole sphere), so a uniform
  distribution is still 1 everywhere.
- **Symmetry**: pose `R` of a symmetric volume is equivalent to `R @ S` for each
  point-group operator `S`. `Cn` and `Dn` have the n-fold axis along z and `Dn`
  a 2-fold along x, as in RELION. `T`, `O` and `I` use scipy's orientation
  (`Rotation.create_group`), which need not match RELION's settings.
