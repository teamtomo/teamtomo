"""One frame for all images of a tilt series, with the tilt axis vertical."""

from __future__ import annotations

import torch
from torch_affine_utils.transforms_3d import Rz, T
from torch_transform_image import affine_transform_image_2d


def align_tilt_images(
    images: torch.Tensor,
    projection_matrices: torch.Tensor,
    tilt_axis_angle: torch.Tensor | float,
    pixel_spacing: float,
    centre: torch.Tensor | None = None,
    shifts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Take the shifts and the in-plane rotation out of the images of a tilt series.

    In the aligned images the tilt axis runs along y and one point of the tomogram stays
    in the middle, so that the sample turns smoothly from one image to the next. Every
    image is resampled once.

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` tilt images.
    projection_matrices : torch.Tensor
        `(t, 4, 4)` matrices that act on zyxw column vectors, from the tomogram to the
        detector, both in Angstroms from their centres, such as
        `TiltSeries.projection_matrices @ TiltSeries.tomo2stage` of
        `torch_cryo_image_models`.
    tilt_axis_angle : torch.Tensor or float
        In-plane rotation of the tilt axis in degrees, one for the series or `(t,)`:
        the `Rz` that the projection matrices apply last.
    pixel_spacing : float
        Of the images, in Angstroms.
    centre : torch.Tensor, optional
        `(3,)` zyx point of the tomogram that stays in the middle, at pixel
        `(h // 2, w // 2)`, in Angstroms from the tomogram's centre, the default.
    shifts : torch.Tensor, optional
        `(n, t, 2)` yx shifts of particles in the images from refinement, in Angstroms,
        added to their projected positions. Their median in each tilt moves the image.

    Returns
    -------
    images : torch.Tensor
        `(t, h, w)` aligned images, with the median of the image where it does not
        reach.
    projection_matrices : torch.Tensor
        `(t, 4, 4)` matrices from the tomogram to the aligned images.
    shifts : torch.Tensor or None
        `(n, t, 2)` what is left of the shifts, in the aligned images.
    """
    n_tilts = len(images)
    if projection_matrices.shape != (n_tilts, 4, 4):
        raise ValueError(
            f"expected a (4, 4) projection matrix for each of {n_tilts} images, got"
            f" shape {tuple(projection_matrices.shape)}"
        )
    matrices = projection_matrices.detach().cpu().float()
    angle = torch.as_tensor(tilt_axis_angle).detach().cpu().float().expand(n_tilts)
    if shifts is not None:
        if shifts.ndim != 3 or shifts.shape[1:] != (n_tilts, 2):
            raise ValueError(
                f"expected (n, {n_tilts}, 2) shifts, got shape {tuple(shifts.shape)}"
            )
        shifts = shifts.detach().cpu().float()
        if len(shifts) > 0:
            common = shifts.median(dim=0).values
            shifts = shifts - common
            matrices = matrices.clone()
            matrices[:, 1:3, 3] += common
        shifts = torch.einsum("tij,ntj->nti", Rz(-angle)[:, 1:3, 1:3], shifts)
    point = torch.zeros(3) if centre is None else centre.detach().cpu().float()
    middle = matrices[:, :3, :3] @ point + matrices[:, :3, 3]
    middle[:, 0] = 0  # depths stay as they are
    aligned = Rz(-angle) @ T(-middle) @ matrices

    h, w = images.shape[-2:]
    pixel = torch.tensor([h // 2, w // 2]).float()
    pull = torch.eye(3).repeat(n_tilts, 1, 1)  # from aligned to original pixels
    pull[:, :2, :2] = Rz(angle)[:, 1:3, 1:3]
    pull[:, :2, 2] = middle[:, 1:] / pixel_spacing + pixel - pull[:, :2, :2] @ pixel
    resampled = []
    for image, matrix in zip(images.float(), pull.to(images.device), strict=True):
        fill = image.median()  # the resampling gives 0 outside the image
        resampled.append(
            affine_transform_image_2d(image - fill, matrix, "bicubic") + fill
        )
    return torch.stack(resampled), aligned, shifts
