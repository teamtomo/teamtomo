# ttviz-tilt-series-alignment

[![License](https://img.shields.io/pypi/l/ttviz-tilt-series-alignment.svg?color=green)](https://github.com/teamtomo/teamtomo/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/ttviz-tilt-series-alignment.svg?color=green)](https://pypi.org/project/ttviz-tilt-series-alignment)
[![Python Version](https://img.shields.io/pypi/pyversions/ttviz-tilt-series-alignment.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Plots to judge a tilt-series alignment by: the tracked points on the images, their paths
through the tilts, the residuals of every tilt and point, and several alignments side by
side.

![Fiducial alignment of EMPIAR-10499 TS_01: beads on three tilts, their paths, and the residual of every tilt and bead](docs/assets/alignment.jpg)

*Gold beads tracked through TS_01 of [EMPIAR-10499](https://www.ebi.ac.uk/empiar/EMPIAR-10499/)
with `torch-tsa-fiducial-tracking`. Three beads at the top right disagree with the
others in some tilts: the bright rows at the bottom.*

[`examples/plot_alignment.py`](examples/plot_alignment.py) draws both figures on this page
for a simulated tilt series, without any data.

## One figure per tilt series

```python
from torch_tsa_fiducial_tracking import track_fiducials
from ttviz_tilt_series_alignment import plot_alignment

# images: (n_tilts, h, w), tilt_series: a coarse alignment of them
tracks = track_fiducials(images, tilt_series, fiducial_diameter=100.0)

fig = plot_alignment(tracks.alignment, images, title="TS_01")
fig.savefig("alignment.png", dpi=150)
```

It takes any result of `torch_tsa_fit_to_tracks.fit_tilt_series`. The images shown are
the tilt closest to 0 and the two with the largest residuals; choose others with
`tilts`. Leave out `images` to plot only the residuals.

### Contrast of the images

The images are drawn low-pass filtered to 50 Å; change it with `lowpass_angstroms`, or
pass `None` to draw them as they are. To see more of the specimen, for example with patch
tracking, pass images that went through the Wiener filter of `torch-fourier-filter`. Gold
beads stand out less in them, since other dark features appear.

```python
from torch_fourier_filter.wiener import ctf_deconvolve

# defocus in micrometers: one number, or a tensor with one per tilt
filtered = ctf_deconvolve(images, pixel_size=10.0, defocus=1.9, ndim=2)
fig = plot_alignment(tracks.alignment, filtered, lowpass_angstroms=None)
```

Filtering changes only how the images look, not the residuals.

## Comparing alignments

`plot_alignment_comparison` compares alignments from any method with a fit to tracked
points, such as fiducials:

```python
from ttviz_tilt_series_alignment import plot_alignment_comparison

fig = plot_alignment_comparison(
    {
        "patch tracking": patches,  # each a TiltSeries
        "projection matching": projection_matching,
        "MissAlignment": learned,
    },
    tracks.alignment,
    title="TS_01",
)
```

![Patch tracking, projection matching and MissAlignment compared with fiducials on EMPIAR-10499 TS_01](docs/assets/comparison.jpg)

It shows how the shifts differ, and the error of each alignment on the tracks in every
tilt. The fit to the tracks has an advantage in the latter, since it was fitted to them.
`residuals_on_tracks` returns the errors, and `plot_alignment_shifts` draws only the
shifts, also without tracks.

Two equally good alignments can have different shifts, because moving the whole
tomogram changes the shift of every tilt. With a `reference`, the plot shows the
difference from it after removing the translation of the tomogram that explains most
of it. `alignment_shifts` returns the same numbers without a plot. All alignments must
hold the same tilts in the same order.

## The parts

Each of these draws into `ax` if you pass one, and returns the figure and axes:

- `plot_tilt_residuals(residuals_yx, tilt_angles, weights)`: the RMS residual of every
  tilt.
- `plot_point_residuals(residuals_yx, tilt_angles, weights)`: a map of the residual of
  every point in every tilt. A bright column is a bad tilt, a bright row a bad point.
- `plot_point_paths(result, image)`: the path of every point through the tilts. A kink
  in all of them is a badly aligned tilt.
- `plot_tracked_points(image, points_yx, pixel_spacing, residuals_yx, weights)`: the
  points of one tilt over its image, with their residuals as enlarged lines and a scale
  bar for both. Lines that
  all point the same way are a shift of the tilt; lines that turn around a centre are a
  rotation; one long line is a badly tracked point.

`rms_per_tilt` returns the numbers behind the bars. The colour scale of the residuals ends at a fixed
`max_residual`, 20 Å by default, so that figures can be compared.

## Conventions

- Positions are yx in Angstroms from the detector centre, pixel `size // 2`, as in
  `TiltSeries.project_points`. Images are drawn with row 0 at the top.
- Residuals are projected minus tracked positions; the lines point from the tracked to
  the projected position.
- Points that the fit rejected (weight 0) are drawn in white on images and
  crossed out in the map of residuals, and do not count in the RMS.
- The functions never save, never select a matplotlib backend, and leave the global
  matplotlib style alone. The look follows the
  [style guide](../../../notes/viz-style.md).
