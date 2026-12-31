"""Plot the alignment of a simulated tilt series.

Simulates tilt images of gold beads, tracks the beads, and writes `alignment.png` and
`comparison.png`. Some things are wrong on purpose, to show what they look like:

- One bead moves relative to the others after 20 degrees. The fit rejects it from there
  on: the bottom row of "Each point".
- The starting alignment is far off in two tilts, -36 and 30 degrees: two bright cells
  in its row of the comparison.
- A second alignment drifts across the tilt axis: a smooth curve, and errors that grow
  towards the high tilts.

One more error was not planned. Two beads pass close to each other, and the tracker
takes one for the other in a few tilts. That is the row above the bottom one, and the
path with a kink.

Needs no data, and runs in about a minute on a CPU. Besides this package it needs
`torch-tsa-fiducial-tracking`.
"""

import torch
from torch_cryo_image_models import TiltSeries
from torch_tsa_fiducial_tracking import track_fiducials

from ttviz_tilt_series_alignment import plot_alignment, plot_alignment_comparison

PIXEL_SPACING = 10.0  # Angstroms
BEAD_DIAMETER = 100.0  # Angstroms
IMAGE_SIZE = 384
TILT_ANGLES = torch.arange(-60.0, 61.0, 3.0)
N_TILTS = len(TILT_ANGLES)
generator = torch.Generator().manual_seed(0)


def make_series(shifts_yx: torch.Tensor) -> TiltSeries:
    """A tilt series with the given shift of each tilt, in Angstroms."""
    return TiltSeries(
        tilt_angles=TILT_ANGLES,
        tilt_axis_angle=torch.tensor(85.0),
        sample_translations=shifts_yx,
        pixel_spacing=PIXEL_SPACING,
    )


# 1. The true geometry: every tilt is shifted by a few nanometres
true_shifts = 40 * torch.randn(N_TILTS, 2, generator=generator)
true_series = make_series(true_shifts)

# 2. Beads at random positions (zyx, in Angstroms from the centre of the tomogram)
extent = torch.tensor([800.0, 3000.0, 3000.0])
beads_zyx = (torch.rand(14, 3, generator=generator) - 0.5) * extent
beads_yx = true_series.project_points(beads_zyx)  # (n_beads, n_tilts, 2)
beads_yx[0, TILT_ANGLES > 20] += torch.tensor([25.0, 10.0])  # this bead moves

# 3. Noisy images with a dark disc for each bead
grid = (torch.arange(IMAGE_SIZE) - IMAGE_SIZE // 2) * PIXEL_SPACING
pixels_yx = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), dim=-1)
images = torch.randn(N_TILTS, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
for bead_yx in beads_yx:
    distances = torch.linalg.norm(pixels_yx - bead_yx[:, None, None], dim=-1)
    images -= 6 * torch.sigmoid((BEAD_DIAMETER / 2 - distances) / 5)

# 4. A starting alignment that is a little off everywhere, and far off in two tilts
start_shifts = true_shifts + 4 * torch.randn(N_TILTS, 2, generator=generator)
start_shifts[[8, 30]] += torch.tensor([60.0, -80.0])
start = make_series(start_shifts)

# 5. Track the beads and fit the alignment to them
tracks = track_fiducials(images, start, fiducial_diameter=BEAD_DIAMETER)

# 6. Is the fit good, and where is it not?
fig = plot_alignment(tracks.alignment, images, title="Simulated tilt series")
fig.savefig("alignment.png", dpi=150)

# 7. How do other alignments compare with it?
drift = torch.stack([(TILT_ANGLES / 60) ** 3 * 100, torch.zeros(N_TILTS)], dim=-1)
fig = plot_alignment_comparison(
    {"starting alignment": start, "drifting": make_series(true_shifts + drift)},
    tracks.alignment,
    title="Simulated tilt series",
)
fig.savefig("comparison.png", dpi=150)
