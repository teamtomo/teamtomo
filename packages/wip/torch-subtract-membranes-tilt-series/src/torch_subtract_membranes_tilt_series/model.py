"""Membrane density model: amplitude(x) * profile(distance to midsurface)."""

import torch
from torch_cubic_spline_grids import CubicBSplineGrid3d

from torch_subtract_membranes_tilt_series.geometry import (
    MembraneGeometry,
    _upsample_shift,
)


class MembraneModel(torch.nn.Module):
    """Density of every membrane in a volume, evaluated at its band voxels.

    For a band voxel x of membrane c

        density(x) = amplitude(x) * profile_c(offset(x) - normal(x) . u(x))

    - profile_c: 1D profile of membrane c, linear interpolation of values on
      bins of `bin_width` voxels over `[-band_halfwidth, band_halfwidth]`,
      tapered to zero at the band edge. Signed profiles need consistently
      oriented normals (`MembraneGeometry.oriented`) and capture asymmetric
      bilayers; with `signed=False` the profile is a function of the
      absolute distance, over `[0, band_halfwidth]`.
    - u(x): smooth 3D displacement of the midsurface (cubic B-spline grid,
      voxels); only its normal component matters.
    - amplitude(x): smooth scale (cubic B-spline grid), 1 at initialisation.

    With `field_step > 1` the two grids are evaluated once per block of
    `field_step**3` voxels, which saves memory on fine grids (the fields vary
    on the scale of `grid_spacing`).
    """

    def __init__(
        self,
        geometry: MembraneGeometry,
        band_halfwidth: float = 7.0,
        bin_width: float = 0.5,
        grid_spacing: float = 25.0,
        signed: bool = True,
        field_step: int = 1,
    ):
        super().__init__()
        self.geometry = geometry
        if signed and not geometry.oriented:
            raise ValueError("signed profiles need oriented normals")
        self.band_halfwidth = band_halfwidth
        self.bin_width = bin_width
        self.signed = signed
        half = int(band_halfwidth / bin_width)
        n_bins = 2 * half + 1 if signed else half + 1
        # distance of bin 0 from the midsurface
        self._start = -half * bin_width if signed else 0.0
        device = geometry.voxels.device
        self.profiles = torch.nn.Parameter(
            torch.zeros(geometry.n_membranes, n_bins, device=device)
        )
        resolution = tuple(max(2, round(n / grid_spacing) + 1) for n in geometry.shape)
        self.displacement = CubicBSplineGrid3d(resolution=resolution, n_channels=3)
        self.amplitude = CubicBSplineGrid3d(resolution=resolution, n_channels=1)
        self.amplitude.data = torch.ones_like(self.amplitude.data)
        self.to(device)
        # the smooth fields are evaluated once per block of field_step^3
        # voxels (at its centre) and shared by the voxels in it
        blocks = torch.div(geometry.voxels, field_step, rounding_mode="floor")
        blocks, self._field_index = torch.unique(
            blocks.cpu(), dim=0, return_inverse=True
        )
        self._field_index = self._field_index.to(device)
        centres = (blocks.to(device).float() + 0.5) * field_step - 0.5
        shape = torch.tensor(geometry.shape, device=device, dtype=torch.float32)
        self._u = centres / (shape - 1)  # spline coordinates

    def distance(self) -> torch.Tensor:
        """`(n,)` distance of each band voxel to its (displaced) midsurface.

        Signed along the oriented normal if `signed`, else absolute.
        """
        g = self.geometry
        u = self.displacement(self._u)[self._field_index]
        d = g.offset - (g.normal * u).sum(-1)
        return d if self.signed else d.abs()

    def taper(self, distance: torch.Tensor) -> torch.Tensor:
        """Cosine taper over the outer 30% of the band."""
        start = 0.7 * self.band_halfwidth
        x = ((distance.abs() - start) / (self.band_halfwidth - start)).clamp(0, 1)
        return 0.5 * (1 + torch.cos(torch.pi * x))

    def sample_profiles(self, distance: torch.Tensor) -> torch.Tensor:
        """Linearly interpolate each voxel's membrane profile at `distance`."""
        n_bins = self.profiles.shape[1]
        position = ((distance - self._start) / self.bin_width).clamp(
            0, n_bins - 1 - 1e-4
        )
        i0 = position.floor().long()
        frac = position - i0
        flat = self.profiles.flatten()
        i0 = self.geometry.label * n_bins + i0
        v0, v1 = flat[i0], flat[i0 + 1]
        return v0 + frac * (v1 - v0)

    def forward(self) -> torch.Tensor:
        """`(n,)` model density at the band voxels."""
        d = self.distance()
        amplitude = self.amplitude(self._u)[self._field_index, 0]
        return amplitude * self.sample_profiles(d) * self.taper(d)

    @torch.no_grad()
    def init_profiles_from_volume(self, volume: torch.Tensor, factor: int = 1) -> None:
        """Mean density of `volume` binned by distance, per membrane.

        The value at the band edge is subtracted so each profile decays to
        zero (for signed profiles, the mean of both edges). In a tomogram
        this profile is blurred by the missing wedge for membranes not
        parallel to the beam; refine it against the tilt images.

        `volume` may be `factor` times coarser than the model grid (see
        `upsample_geometry`); each band voxel then takes the value of the
        coarse voxel it lies in.
        """
        g = self.geometry
        coarse = tuple(n // factor for n in g.shape)
        shift = _upsample_shift(coarse, factor).to(g.voxels.device)
        index = torch.div(g.voxels - shift, factor, rounding_mode="floor")
        values = volume[index[:, 0], index[:, 1], index[:, 2]]
        n_bins = self.profiles.shape[1]
        position = (self.distance() - self._start) / self.bin_width
        bins = position.round().long().clamp(0, n_bins - 1)
        flat = g.label * n_bins + bins
        size = g.n_membranes * n_bins
        sums = torch.zeros(size, device=volume.device).index_add_(0, flat, values)
        counts = torch.zeros(size, device=volume.device).index_add_(
            0, flat, torch.ones_like(values)
        )
        profiles = (sums / counts.clamp_min(1)).view(g.n_membranes, n_bins)
        edges = (
            profiles[:, -3:] if not self.signed else profiles[:, [0, 1, 2, -3, -2, -1]]
        )
        self.profiles.data = profiles - edges.mean(-1, keepdim=True)

    def profile_distances(self) -> torch.Tensor:
        """`(n_bins,)` distance of each profile bin from the midsurface, in voxels."""
        n_bins = self.profiles.shape[1]
        return self._start + self.bin_width * torch.arange(n_bins)
