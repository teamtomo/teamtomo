# etomofiles

[![License](https://img.shields.io/pypi/l/etomofiles.svg?color=green)](https://github.com/teamtomo/etomofiles/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/etomofiles.svg?color=green)](https://pypi.org/project/etomofiles)
[![Python Version](https://img.shields.io/pypi/pyversions/etomofiles.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/etomofiles/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/etomofiles/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/teamtomo/etomofiles/branch/main/graph/badge.svg)](https://codecov.io/gh/teamtomo/etomofiles)

A Python package for reading IMOD etomo alignment files into pandas DataFrames, and for
writing `.xf` and `.tlt` files.

## Overview

`etomofiles` provides a way to extract metadata from etomo alignment directories and convert them into structured pandas DataFrames. 

## Installation

```bash
pip install etomofiles
```

## Quick Start

```python
import etomofiles

# Read etomo alignment data
df = etomofiles.read("/path/to/etomo/directory")

print(df.head())

```

## DataFrame Columns

The resulting DataFrame contains the following columns:

| Column | Description |
|--------|-------------|
| `image_path` | Path to specific image in tilt series (e.g., `TS_001.st[0]`) |
| `idx_tilt` | Index of the tilt image (0-based) |
| `tilt_axis_angle` | Tilt axis rotation angle (degrees) |
| `rawtlt` | Raw tilt angle (degrees) |
| `tlt` | Corrected tilt angle (degrees) |
| `xtilt` | Tilt around x-axis |
| `xf_a11`, `xf_a12`, `xf_a21`, `xf_a22`, `xf_dx`, `xf_dy` | xf transformation matrix elements |
| `excluded` | Boolean indicating if view was excluded |

## xf Utilities

Get xf as numpy array:

```python
import etomofiles

# Read alignment data
df = etomofiles.read("TS_001/")

# Get xf as numpy array:
xf_matrices = etomofiles.df_to_xf(df)

# Each matrix represents an affine transformation:
# [[A11, A12, DX],
#  [A21, A22, DY]]
# where X' = A11*X + A12*Y + DX
#       Y' = A21*X + A22*Y + DY

# Also works directly with files
xf_matrices = etomofiles.df_to_xf("TS_001/TS_001.xf")

# Choose row ordering convention
xf_xy = etomofiles.df_to_xf(df)  # default xy
# Each matrix is [[A11, A12, DX], [A21, A22, DY]]

xf_yx = etomofiles.df_to_xf(df, yx=True)  # yx
# Each matrix is [[A22, A21, DY], [A12, A11, DX]]

```

## Writing files

`write_xf` and `write_tlt` write files in the same format as IMOD. `.rawtlt` and
`.xtilt` files have the format of `.tlt` files. The other files of an etomo
directory (e.g. `.edf`) can't be written.

```python
etomofiles.write_xf("TS_001.xf", xf_matrices)  # (n, 2, 3) matrices
etomofiles.write_xf("TS_001.xf", xf_yx, yx=True)  # the same file
etomofiles.write_tlt("TS_001.tlt", df["tlt"])
```

To make the matrices from the tilt axis angle and the shifts of each image, use
`alignment_to_xf`. `xf_to_alignment` does the inverse:

```python
xf_matrices = etomofiles.alignment_to_xf(rotation, shifts)
rotation, shifts = etomofiles.xf_to_alignment(xf_matrices)
```

- `rotation` is the angle of the tilt axis in degrees, counterclockwise from the
  y axis, as in IMOD.
- `shifts` are the xy positions in the raw images, in pixels from their centres, of
  the point that is moved to the centre. With `yx=True`, both the shifts and the
  matrices are in yx order.

IMOD and RELION expect a line in the `.xf` file for each image of the tilt series. If
some images have no transform, give the 0-based indices of those that do and the
number of images. The others get the identity:

```python
etomofiles.write_xf("TS_001.xf", xf_matrices, idx_tilt=[1, 2, 4], n_images=5)
```

### From AreTomo

[`alnfile`](https://pypi.org/project/alnfile) makes the matrices from an AreTomo
`.aln` file:

```python
import alnfile
import etomofiles

aln = alnfile.read("TS_001.aln")
etomofiles.write_xf("TS_001.xf", alnfile.df_to_xf(aln))
etomofiles.write_tlt("TS_001.tlt", aln["tilt"])
```

This writes only the images that AreTomo aligned. If it left out dark images, use
`idx_tilt` and `n_images` as above.
