# torch-tsa-projection-matching

[![License](https://img.shields.io/pypi/l/torch-tsa-projection-matching.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/algorithms/torch-tsa-projection-matching/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-tsa-projection-matching.svg?color=green)](https://pypi.org/project/torch-tsa-projection-matching)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-tsa-projection-matching.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Marker-free tilt-series alignment by projection matching in PyTorch.

`torch-tsa-projection-matching` refines the per-tilt shifts of a
`torch_cryo_image_models.TiltSeries` by matching each tilt image to a reprojection
of the tomogram reconstructed from all the other tilts, the fine-alignment
approach of AreTomo. It needs no fiducials.

## How it works

- Each sweep works outwards from the tilt closest to 0. Every other tilt, in
  order of increasing tilt angle, is cross-correlated with the projection (at
  its own geometry) of the tomogram of the lower tilts, and its shift is updated
  by the correlation peak before the next tilt is matched. Sweeps repeat until
  the updates are below a tolerance (usually 3-4 sweeps).
- Matching against the lower tilts anchors the alignment at 0 degrees. Matching
  each tilt against all the other tilts instead lets the alignment drift by
  tens of Angstroms over successive sweeps on real data.
- The tomogram is a weighted backprojection in real space (ramp filter
  perpendicular to the tilt axis) using the `TiltSeries` projection, but it is
  never built for the matching. A pixel of a projection sums the tomogram along
  its ray, and that ray crosses each contributing image along a straight segment
  perpendicular to the tilt axis, so the pixel is a sum of means along segments.
  With every image integrated once in that direction, each mean is the difference
  of two samples (`SlabReprojector`).
- At each sweep the specimen slab is found in a thick reconstruction, and
  matching uses only that slab. A slab much thicker than the specimen weakens
  the 3D constraint; one thinner than the specimen biases the alignment.
- The part of the updates that only translates the tomogram is removed, so
  the tomogram stays where the starting geometry put it.

## Usage

```python
from torch_tsa_projection_matching import align_by_projection_matching

# images: (n_tilts, h, w) at low resolution (about 20 A pixels), in the order of
# tilt_series.tilt_angles; tilt_series.pixel_spacing is the images' spacing
result = align_by_projection_matching(images, tilt_series, thickness=4000.0)

result.tilt_series  # refined TiltSeries
result.slab  # (z_center, thickness) of the slab used, Angstroms
result.correlation  # (n_tilts,) final correlation with the reprojection
```

`thickness` is the range searched for the specimen; it should comfortably
contain it.

## Acknowledgements

The alignment strategy follows AreTomo. Projecting a tomogram straight from the
tilt images it is made of, instead of from a volume, is inspired by
[Quinoa](https://github.com/thomasfrosio/quinoa) and
[noa](https://github.com/thomasfrosio/noa) by Thomas Frosio, which project from
central slices in Fourier space; the method and the code here are our own.
