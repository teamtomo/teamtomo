"""Membrane density model: amplitude(x) * profile(distance to midsurface)."""

import torch
from torch_cubic_spline_grids import CubicBSplineGrid3d

from torch_subtract_membranes_tilt_series.geometry import MembraneGeometry


class MembraneModel(torch.nn.Module):
    """Density of every membrane in a volume, evaluated at its band voxels.

    For a band voxel x of membrane c

        density(x) = amplitude(x) * profile_c(|offset(x) - normal(x) . u(x)|)

    - profile_c: 1D profile of membrane c, linear interpolation of values on
      `n_bins` bins over `[0, band_halfwidth]` voxels, tapered to zero at the
      band edge. Unsigned: the bilayer is treated as symmetric.
    - u(x): smooth 3D displacement of the midsurface (cubic B-spline grid,
      voxels); only its normal component matters.
    - amplitude(x): smooth scale (cubic B-spline grid), 1 at initialisation.
    """

    def __init__(
        self,
        geometry: MembraneGeometry,
        band_halfwidth: float = 7.0,
        bin_width: float = 0.5,
        grid_spacing: float = 25.0,
    ):
        super().__init__()
        self.geometry = geometry
        self.band_halfwidth = band_halfwidth
        self.bin_width = bin_width
        n_bins = int(band_halfwidth / bin_width) + 1
        device = geometry.voxels.device
        self.profiles = torch.nn.Parameter(
            torch.zeros(geometry.n_membranes, n_bins, device=device)
        )
        resolution = tuple(max(2, round(n / grid_spacing) + 1) for n in geometry.shape)
        self.displacement = CubicBSplineGrid3d(resolution=resolution, n_channels=3)
        self.amplitude = CubicBSplineGrid3d(resolution=resolution, n_channels=1)
        self.amplitude.data = torch.ones_like(self.amplitude.data)
        self.to(device)
        shape = torch.tensor(geometry.shape, device=device, dtype=torch.float32)
        self._u = geometry.voxels.float() / (shape - 1)  # spline coordinates

    def distance(self) -> torch.Tensor:
        """`(n,)` unsigned distance of each band voxel to its midsurface."""
        g = self.geometry
        u = self.displacement(self._u)
        return (g.offset - (g.normal * u).sum(-1)).abs()

    def taper(self, distance: torch.Tensor) -> torch.Tensor:
        """Cosine taper over the outer 30% of the band."""
        start = 0.7 * self.band_halfwidth
        x = ((distance - start) / (self.band_halfwidth - start)).clamp(0, 1)
        return 0.5 * (1 + torch.cos(torch.pi * x))

    def sample_profiles(self, distance: torch.Tensor) -> torch.Tensor:
        """Linearly interpolate each voxel's membrane profile at `distance`."""
        n_bins = self.profiles.shape[1]
        position = (distance / self.bin_width).clamp(0, n_bins - 1 - 1e-4)
        i0 = position.floor().long()
        frac = position - i0
        row = self.profiles[self.geometry.label]  # (n, n_bins)
        v0 = row.gather(1, i0[:, None])[:, 0]
        v1 = row.gather(1, (i0 + 1)[:, None])[:, 0]
        return v0 + frac * (v1 - v0)

    def forward(self) -> torch.Tensor:
        """`(n,)` model density at the band voxels."""
        d = self.distance()
        amplitude = self.amplitude(self._u)[:, 0]
        return amplitude * self.sample_profiles(d) * self.taper(d)

    @torch.no_grad()
    def init_profiles_from_volume(self, volume: torch.Tensor) -> None:
        """Mean density of `volume` binned by distance, per membrane.

        The value at the band edge is subtracted so each profile decays to
        zero. In a tomogram this profile is blurred by the missing wedge for
        membranes not parallel to the beam; refine it against the tilt
        images.
        """
        g = self.geometry
        values = volume[g.voxels[:, 0], g.voxels[:, 1], g.voxels[:, 2]]
        n_bins = self.profiles.shape[1]
        bins = (self.distance() / self.bin_width).round().long().clamp(0, n_bins - 1)
        flat = g.label * n_bins + bins
        size = g.n_membranes * n_bins
        sums = torch.zeros(size, device=volume.device).index_add_(0, flat, values)
        counts = torch.zeros(size, device=volume.device).index_add_(
            0, flat, torch.ones_like(values)
        )
        profiles = (sums / counts.clamp_min(1)).view(g.n_membranes, n_bins)
        self.profiles.data = profiles - profiles[:, -3:].mean(-1, keepdim=True)
