"""Solvent electrostatic potentials in volts."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from .occupancy import vdw_probe_occupancy
from .shang_sigworth import shang_sigworth_density

if TYPE_CHECKING:
    import torch

DEFAULT_ICE_POTENTIAL_V = 3.6


def constant_solvent_potential(
    occupancy: torch.Tensor,
    *,
    ice_potential_V: float = DEFAULT_ICE_POTENTIAL_V,
) -> torch.Tensor:
    """Constant bulk-ice potential outside the protein.

    Parameters
    ----------
    occupancy : torch.Tensor
        Solvent occupancy in ``[0, 1]`` (``1`` = full solvent).
    ice_potential_V : float
        Bulk amorphous-ice mean inner potential in volts.

    Returns
    -------
    torch.Tensor
        Solvent potential in volts, same shape as ``occupancy``.
    """
    return occupancy * ice_potential_V


def shang_sigworth_solvent_potential(
    dist_map: torch.Tensor,
    nearest_atomic_numbers: torch.Tensor,
    *,
    ice_potential_V: float = DEFAULT_ICE_POTENTIAL_V,
    probe_radius: float = 1.4,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shang-Sigworth continuum solvent potential in volts.

    The Eq. 1 hydration density is multiplied by ``mask`` and scaled by
    ``ice_potential_V`` (Eq. 3 of Shang & Sigworth, 2012). For the published
    model pass the mask from `shang_sigworth_mask`, as
    `solvent_potential_from_structure_3d` does.

    Leaving out ``mask`` is deprecated and raises a ``FutureWarning``; it will
    become required and ``probe_radius`` will be removed. Without a mask the
    density is zeroed where ``dist_map < probe_radius``, which is not the
    published model: it removes the inner part of the hydration layer and
    overestimates the volume the protein excludes. To keep that result, pass
    ``mask=vdw_probe_occupancy(dist_map, probe_radius=1.4)``.

    Parameters
    ----------
    dist_map : torch.Tensor
        Surface distances in Angstroms.
    nearest_atomic_numbers : torch.Tensor
        Nearest-atom Z map.
    ice_potential_V : float
        Bulk ice MIP in volts (multiplies normalized density).
    probe_radius : float
        Deprecated. Probe radius used to zero the protein interior when
        ``mask`` is None.
    mask : torch.Tensor | None
        Solvent mask m(r), same shape as ``dist_map`` (``True``/1 = solvent
        allowed), from `shang_sigworth_mask`.

    Returns
    -------
    torch.Tensor
        Solvent potential in volts.
    """
    density = shang_sigworth_density(dist_map, nearest_atomic_numbers)
    if mask is None:
        warnings.warn(
            "shang_sigworth_solvent_potential without a mask is not the published "
            "Shang-Sigworth model, and mask will become required. Pass "
            "mask=shang_sigworth_mask(...) for the published model, or "
            "mask=vdw_probe_occupancy(dist_map, probe_radius=...) to keep the "
            "current result.",
            FutureWarning,
            stacklevel=2,
        )
        occupancy = vdw_probe_occupancy(dist_map, probe_radius=probe_radius)
    else:
        if mask.shape != dist_map.shape:
            raise ValueError(
                f"mask must have the shape of dist_map {tuple(dist_map.shape)}, "
                f"got {tuple(mask.shape)}"
            )
        occupancy = mask.to(dtype=density.dtype)
    return ice_potential_V * density * occupancy
