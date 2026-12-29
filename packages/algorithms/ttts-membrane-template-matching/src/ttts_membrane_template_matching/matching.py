"""Searching for a membrane protein along segmented membranes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from ttts_template_matching import TemplateMatches, match_template

from .surface import membrane_orientation_limit

if TYPE_CHECKING:
    from torch_cryo_image_models import TiltSeries

    from .template import MembraneTemplate


def match_membrane_template(
    images: torch.Tensor,
    tilt_series: TiltSeries,
    template: MembraneTemplate,
    membrane: torch.Tensor,
    rotations: torch.Tensor,
    volume_shape: tuple[int, int, int],
    resolution: float,
    max_tilt: float = 45.0,
    max_offset: float = 30.0,
    either_way: bool = True,
    membrane_options: dict[str, Any] | None = None,
    **options: Any,
) -> TemplateMatches:
    """Score a template at every position on a membrane, upright within `max_tilt`.

    The scores are those of `ttts_template_matching.match_template`, for only the
    positions and rotations that a membrane protein can have.

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` whitened tilt images with the pixel spacing of the template.
    tilt_series : TiltSeries
        Its geometry, `ctf` and `exposures`, on the device of `images`. The `ctf` is
        required: it also says that particles are dark in the images.
    template : MembraneTemplate
        From `template_from_structure` or `template_from_map`.
    membrane : torch.Tensor
        `(d, h, w)` membrane probabilities or mask, such as from
        `torch_segment_tomogram.predict_probabilities`. It covers the same region as the
        volume and may have larger or smaller voxels.
    rotations : torch.Tensor
        `(r, 3, 3)` rotations to choose from, spread over all orientations, such as
        `torch_so3.uniform_grid_with_max_error`.
    volume_shape : tuple[int, int, int]
        Voxels of the tomogram.
    resolution : float
        Finest detail to compare, in Angstroms.
    max_tilt, max_offset, either_way
        As in `membrane_orientation_limit`.
    membrane_options : dict | None
        More options of `membrane_orientation_limit`.
    **options
        More options of `match_template`, such as `whitening`.

    Returns
    -------
    TemplateMatches
        Its positions are those of the middle of the membrane in each particle. Use
        `template.source_poses` to place the structure or map.
    """
    probabilities = membrane.to(images.device, torch.float32)
    if probabilities.shape != tuple(volume_shape):
        probabilities = F.interpolate(
            probabilities[None, None], size=volume_shape, mode="trilinear"
        )[0, 0]
    limit = membrane_orientation_limit(
        probabilities, template.pixel_spacing, max_tilt, max_offset,
        either_way=either_way, **(membrane_options or {}),
    )  # fmt: skip
    return match_template(
        images, tilt_series, template.density, rotations, volume_shape,
        template.pixel_spacing, resolution, orientation_limit=limit, **options,
    )  # fmt: skip


def particles_to_star(
    positions: torch.Tensor, rotations: torch.Tensor, scores: torch.Tensor, name: str
) -> pd.DataFrame:
    """Particles as a RELION 5 particle table, for `starfile.write`.

    Parameters
    ----------
    positions, rotations, scores : torch.Tensor
        `(n, 3)` zyx Angstroms from the tomogram's centre, `(n, 3, 3)` zyx rotations and
        `(n,)` scores, as from `TemplateMatches.find_particles`.
    name : str
        The tomogram's name.

    Returns
    -------
    pandas.DataFrame
    """
    z, y, x = positions.cpu().T.numpy()
    xyz = rotations.cpu().flip(1, 2).numpy()
    # RELION's matrix of these angles is the transpose of scipy's intrinsic "ZYZ"
    rot, tilt, psi = Rotation.from_matrix(xyz).inv().as_euler("ZYZ", degrees=True).T
    return pd.DataFrame(
        {
            "rlnTomoName": name,
            "rlnCenteredCoordinateXAngst": x,
            "rlnCenteredCoordinateYAngst": y,
            "rlnCenteredCoordinateZAngst": z,
            "rlnAngleRot": rot,
            "rlnAngleTilt": tilt,
            "rlnAnglePsi": psi,
            "rlnAutopickFigureOfMerit": scores.cpu().numpy(),
        }
    )
