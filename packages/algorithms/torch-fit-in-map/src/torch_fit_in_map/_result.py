"""AlignmentResult dataclass returned by all alignment functions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass
class AlignmentResult:
    """Result of a volume alignment operation.

    Attributes
    ----------
    rotation_matrix : torch.Tensor
        `(3, 3)` rotation matrix in zyx convention.  This is the matrix M to
        pass as `matrices` to
        `affine_transform_image_3d(mobile, T(c) @ M_4x4 @ T(-c), ...,
        zyx_matrices=True)` to rotate the mobile volume onto the reference.
    translation_pixels : torch.Tensor
        `(3,)` translation vector in zyx pixels.  After applying the rotation,
        translate the mobile by `-translation_pixels` to align it with the
        reference (pull convention: pass `T(-translation_pixels)` to
        `affine_transform_image_3d`).
    score : float
        Alignment score; higher is better. Its scale depends on the producing
        function: `gradient_refine` (and `fit_map_in_map` with refinement)
        returns the negated final loss, i.e. the normalized cross-correlation
        (at most 1.0) for `loss="ncc"` or the negative mean squared error for
        `loss="mse"`. `projection_align` returns the peak 2-D normalized
        cross-correlation averaged over its three views (at most 1.0).
        `exhaustive_search` returns the peak of an FFT cross-correlation
        computed from zero-mean, unit-variance volumes; it is not divided by
        the voxel count and so is not bounded by 1.0.
    simulated_potential : torch.Tensor or None
        `(d, h, w)` simulated potential volume generated during
        `fit_map_in_structure` / `fit_structure_in_map`; `None` unless
        `save_simulated=True` was set.
    translation_angstroms : torch.Tensor or None
        `(3,)` translation in Angstroms.  Populated only when
        `pixel_size_angstroms` is supplied to the alignment function.
    sim_box_size : int or None
        Cubic box size, in voxels, of the potential simulated by
        `fit_structure_in_map` before it was cropped or padded to the
        reference map.  `apply_alignment_to_structure` reads it to put the
        atoms where the simulation put their potential.  `None` for other
        alignment functions.
    """

    rotation_matrix: torch.Tensor
    translation_pixels: torch.Tensor
    score: float
    simulated_potential: torch.Tensor | None = field(default=None, repr=False)
    translation_angstroms: torch.Tensor | None = field(default=None, repr=False)
    sim_box_size: int | None = None
