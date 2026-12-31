"""Reprojection of a slab backprojected from tilt images, without the slab."""

import math

import torch
import torch.nn.functional as F

_SOURCES_PER_BATCH = 16


class SlabReprojector:
    """Projections, at any tilt, of a slab backprojected from other tilts' images.

    A pixel of tilt `t` sums the slab along its ray, and every point of that
    ray reads image `s` at its own projection. The ray crosses image `s` along
    a straight segment, so the pixel is a sum over the images of their means
    along one segment each; no volume is needed. Rays of any tilt move
    perpendicular to the tilt axis in every image. Each image is therefore
    turned once so that its columns run across its tilt axis and summed along
    them; the mean along a segment is then a difference of two samples.

    X-tilts that differ between tilts make rays drift along the tilt axis. The
    slab is then split into layers thin enough that they drift by less than a
    pixel within each.

    Parameters
    ----------
    images : torch.Tensor
        `(n_tilts, h, w)` images to backproject, zero outside.
    matrices : torch.Tensor
        `(n_tilts, 2, 3)` linear part of the projections (`affine_projection`).
    tilt_axis_angles : torch.Tensor
        `(n_tilts, )` in-plane angles of the tilt axis, in degrees.
    pixel_spacing : float
        Pixel spacing of the images in Angstroms.
    """

    def __init__(
        self,
        images: torch.Tensor,
        matrices: torch.Tensor,
        tilt_axis_angles: torch.Tensor,
        pixel_spacing: float,
    ) -> None:
        device = images.device
        self.image_shape = images.shape[-2:]
        self.pixel_spacing = pixel_spacing
        angles = torch.deg2rad(tilt_axis_angles.to(device).float())
        cos, sin = torch.cos(angles), torch.sin(angles)
        # yx offset in an image -> (along, across) its tilt axis
        self.to_axis_frame = torch.stack(
            [torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=-2
        )
        self.running_sums = _running_sums(images, self.to_axis_frame)
        # tilt t's detector position p, at depth z in the tomogram, lies in
        # image s at in_plane[t, s] @ p + per_depth[t, s] * z (+ offsets)
        a, b, c, d = matrices[:, :, 1:].flatten(1).unbind(dim=1)
        inverse = torch.stack([d, -b, -c, a], dim=1).reshape(-1, 2, 2)
        inverse = inverse / (a * d - b * c)[:, None, None]
        turned = self.to_axis_frame @ matrices
        self.in_plane = turned[None, :, :, 1:] @ inverse[:, None]
        self.per_depth = (
            turned[None, :, :, 0] - (self.in_plane @ matrices[:, None, :, :1])[..., 0]
        )
        self.largest_drift = float(self.per_depth[..., 0].abs().max())
        h, w = self.image_shape
        self.pixel_y = torch.arange(h, device=device).float()[:, None] - h // 2
        self.pixel_x = torch.arange(w, device=device).float()[None, :] - w // 2

    def project(
        self, tilt: int, sources: torch.Tensor, offsets: torch.Tensor, slab: tuple
    ) -> torch.Tensor:
        """Projection at `tilt` of the slab backprojected from the images `sources`.

        Parameters
        ----------
        tilt : int
            Index of the tilt to project at.
        sources : torch.Tensor
            Indices of the images to backproject.
        offsets : torch.Tensor
            `(n_tilts, 2)` detector positions of the tomogram center (Angstroms).
        slab : tuple[float, float]
            `(z_center, thickness)` of the slab in Angstroms.

        Returns
        -------
        torch.Tensor
            `(h, w)` projection, as the mean over the slab's depth.
        """
        z_center, thickness = slab
        n_layers = max(
            1, math.ceil(self.largest_drift * thickness / self.pixel_spacing)
        )
        layer = thickness / n_layers
        projection = torch.zeros(self.image_shape, device=offsets.device)
        for i in range(n_layers):
            z = z_center - thickness / 2 + (i + 0.5) * layer
            for batch in sources.split(_SOURCES_PER_BATCH):
                projection += self._project_layer(tilt, batch, offsets, z, layer)
        return projection / n_layers

    def _project_layer(
        self,
        tilt: int,
        sources: torch.Tensor,
        offsets: torch.Tensor,
        z: float,
        thickness: float,
    ) -> torch.Tensor:
        """Sum over `sources` of their means along the segments through one layer."""
        in_plane = self.in_plane[tilt, sources]
        per_depth = self.per_depth[tilt, sources]
        middle = (
            (self.to_axis_frame[sources] @ offsets[sources, :, None])[..., 0]
            - in_plane @ offsets[tilt]
            + per_depth * z
        ) / self.pixel_spacing
        along, across = (
            in_plane[:, i, 0, None, None] * self.pixel_y
            + in_plane[:, i, 1, None, None] * self.pixel_x
            + middle[:, i, None, None]
            for i in (0, 1)
        )
        # a segment of one pixel is linear interpolation: no shorter ones
        half = per_depth[:, 1].abs() * thickness / 2 / self.pixel_spacing
        half = half.clamp(min=0.5)[:, None, None]
        rows, columns = self.running_sums.shape[-2:]
        y = 2 * (along + rows // 2) / (rows - 1) - 1
        # the sums are constant past the last column: hold positions at the border
        # (MPS has no border padding)
        ends = [
            torch.stack(
                [
                    (2 * (across + end + columns // 2) / (columns - 1) - 1).clamp(
                        -1, 1
                    ),
                    y,
                ],
                dim=-1,
            )
            for end in (-half, half)
        ]
        low, high = F.grid_sample(
            self.running_sums[sources, None],
            torch.cat(ends, dim=1),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[:, 0].chunk(2, dim=1)
        return ((high - low) / (2 * half)).sum(dim=0)


def _running_sums(images: torch.Tensor, to_axis_frame: torch.Tensor) -> torch.Tensor:
    """Images turned into their axis frame and integrated across the tilt axis.

    Returns `(n, rows, columns)` with an odd number of rows and columns: the
    value at `rows // 2 + along, columns // 2 + across` is the integral of the
    image, at `along`, up to `across` (pixels from the image center). The outer
    rows are zero.
    """
    n, h, w = images.shape
    device = images.device
    # half extents of the turned images; the images are zero outside
    along, across = (
        to_axis_frame.abs().cpu()
        @ torch.tensor([h // 2 + 1.0, w // 2 + 1.0])
    ).amax(dim=0).ceil().int().tolist()  # fmt: skip
    rows = torch.arange(-along, along + 1, device=device).float()[:, None]
    columns = torch.arange(-across, across, device=device).float()[None, :] + 0.5
    # the inverse of a rotation is its transpose
    y, x = (
        to_axis_frame[:, 0, i, None, None] * rows
        + to_axis_frame[:, 1, i, None, None] * columns
        for i in (0, 1)
    )
    grid = torch.stack(
        [2 * (x + w // 2) / (w - 1) - 1, 2 * (y + h // 2) / (h - 1) - 1], dim=-1
    )
    turned = F.grid_sample(
        images[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0]
    turned = F.pad(turned, [1, 0])
    turned[:, [0, -1]] = 0.0
    return torch.cumsum(turned, dim=-1)
