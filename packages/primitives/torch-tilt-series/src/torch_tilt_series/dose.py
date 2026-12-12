"""Exposure order and accumulated dose of the tilts in a tilt series."""

from typing import Literal, get_args

import torch

TiltScheme = Literal["continuous", "bidirectional", "dose_symmetric"]


def exposure_order_and_dose(
    tilt_angles: torch.Tensor,
    dose_per_tilt: float,
    scheme: TiltScheme = "dose_symmetric",
    starting_angle: float = 0.0,
    group_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exposure order and pre-exposure dose of each tilt under a tilt scheme.

    The schemes, for tilts at -9, -6, ..., 9 degrees starting from 0:

    - `"continuous"`: lowest to highest angle.
      -9, -6, -3, 0, 3, 6, 9
    - `"bidirectional"`: the starting tilt up to the highest angle, then from
      just below the starting tilt down to the lowest.
      0, 3, 6, 9, -3, -6, -9
    - `"dose_symmetric"` (Hagen): the starting tilt, then alternating groups of
      `group_size` tilts above and below it, moving outwards. The starting tilt
      is not part of a group. Once one side runs out, the other continues.
      0, 3, -3, 6, -6, 9, -9 for `group_size=1`
      0, 3, 6, -3, -6, 9, -9 for `group_size=2`

    For a series acquired in the opposite direction, negate both `tilt_angles`
    and `starting_angle`.

    Parameters
    ----------
    tilt_angles : torch.Tensor
        `(n_tilts,)` tilt angles in degrees, in any order.
    dose_per_tilt : float
        Dose of one tilt image, in electrons per square Angstrom.
    scheme : {"continuous", "bidirectional", "dose_symmetric"}
        Order in which the tilts were acquired.
    starting_angle : float
        Angle in degrees of the first tilt; the closest of `tilt_angles` is
        used. Ignored by the continuous scheme.
    group_size : int
        Number of consecutive tilts on one side before switching to the other.
        Only used by the dose-symmetric scheme.

    Returns
    -------
    exposure_order : torch.Tensor
        `(n_tilts,)` integer position of each tilt in the acquisition,
        starting from 0.
    pre_exposure_dose : torch.Tensor
        `(n_tilts,)` dose accumulated before each tilt, in electrons per square
        Angstrom. Excludes the dose of the tilt itself, so the first is 0.

    Both are in the order of `tilt_angles` and on its device.
    """
    tilt_angles = torch.as_tensor(tilt_angles)
    if tilt_angles.ndim != 1 or len(tilt_angles) == 0:
        raise ValueError(
            f"tilt_angles must have shape (n_tilts,), got {tuple(tilt_angles.shape)}"
        )
    if scheme not in get_args(TiltScheme):
        raise ValueError(f"scheme must be one of {get_args(TiltScheme)}, got {scheme}")
    if group_size < 1:
        raise ValueError(f"group_size must be at least 1, got {group_size}")

    angles = tilt_angles.tolist()
    # indices into tilt_angles, by ascending angle and then in acquisition order
    ascending = sorted(range(len(angles)), key=angles.__getitem__)
    if scheme == "continuous":
        acquired = ascending
    else:
        start = min(
            range(len(angles)),
            key=lambda i: abs(angles[ascending[i]] - starting_angle),
        )
        above = ascending[start + 1 :]
        below = ascending[:start][::-1]
        # bidirectional is the dose-symmetric scheme with one group per side
        step = group_size if scheme == "dose_symmetric" else len(angles)
        acquired = [ascending[start]]
        for i in range(0, len(angles), step):
            acquired += above[i : i + step] + below[i : i + step]

    device = tilt_angles.device
    exposure_order = torch.empty(len(angles), dtype=torch.long, device=device)
    exposure_order[torch.tensor(acquired, device=device)] = torch.arange(
        len(angles), device=device
    )
    return exposure_order, exposure_order * float(dose_per_tilt)
