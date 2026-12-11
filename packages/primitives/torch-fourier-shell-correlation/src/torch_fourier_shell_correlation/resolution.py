"""Single-number summaries of Fourier ring/shell correlation curves."""

import torch
from torch_grid_utils import fftfreq_shell_centers


def fsc_frequencies(
    sidelength: int,
    pixel_spacing: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Spatial frequency of each shell of an FRC/FSC curve.

    Shell ``k`` is at ``k / (sidelength * pixel_spacing)``, matching the shells of
    :func:`fourier_ring_correlation` and :func:`fourier_shell_correlation`.

    Parameters
    ----------
    sidelength: int
        Real-space size of the images, the smallest dimension for rectangular images.
    pixel_spacing: float
        Pixel spacing in Ångströms. The default of 1 gives cycles per pixel.
    device: torch.device | None
        PyTorch device on which the returned tensor will be stored.

    Returns
    -------
    frequencies: torch.Tensor
        ``(sidelength // 2 + 1, )`` array of shell frequencies in cycles per Ångström.
    """
    return fftfreq_shell_centers(sidelength, device=device) / pixel_spacing


def fsc_resolution(
    fsc_curve: torch.Tensor,
    pixel_spacing: float,
    threshold: float = 0.143,
    sidelength: int | None = None,
) -> float:
    """Resolution in Ångströms at which an FRC/FSC curve first drops below a threshold.

    Shells are searched from the first non-DC shell outwards. At the first shell ``k``
    with ``fsc_curve[k] < threshold`` the crossing frequency is linearly interpolated
    between shells ``k - 1`` and ``k`` and returned as a resolution (``1 / frequency``).

    - If shell 1 is already below the threshold, the crossing is interpolated between
      the DC shell (FSC = 1 by convention) and shell 1, so the resolution is finite
      but coarser than ``sidelength * pixel_spacing``.
    - If the curve never drops below the threshold, the resolution of the last shell
      is returned: ``2 * pixel_spacing`` (Nyquist) for an even ``sidelength``.

    Parameters
    ----------
    fsc_curve: torch.Tensor
        ``(n_shells, )`` FRC/FSC curve, e.g. from :func:`fourier_shell_correlation`.
    pixel_spacing: float
        Pixel spacing in Ångströms.
    threshold: float
        FSC threshold, e.g. 0.143 for half maps or 0.5 against a reference.
    sidelength: int | None
        Real-space size the curve was computed from. Defaults to the even size
        ``2 * (n_shells - 1)``; pass it for odd-sized images.

    Returns
    -------
    resolution: float
        Resolution in Ångströms.
    """
    if fsc_curve.ndim != 1:
        raise ValueError(
            f"fsc_curve must be 1D (n_shells, ), got shape {tuple(fsc_curve.shape)}."
        )
    n_shells = fsc_curve.shape[0]
    if n_shells < 2:
        raise ValueError("fsc_curve must have at least 2 shells.")
    if sidelength is None:
        sidelength = 2 * (n_shells - 1)
    if sidelength // 2 + 1 != n_shells:
        raise ValueError(
            f"sidelength {sidelength} gives {sidelength // 2 + 1} shells, "
            f"fsc_curve has {n_shells}."
        )
    frequencies = fsc_frequencies(sidelength, pixel_spacing).tolist()
    curve = fsc_curve.detach().cpu().double().tolist()

    for k in range(1, n_shells):
        if curve[k] < threshold:
            # curve[k - 1] >= threshold > curve[k], so the denominator is positive
            t = (curve[k - 1] - threshold) / (curve[k - 1] - curve[k])
            frequency = frequencies[k - 1] + t * (frequencies[k] - frequencies[k - 1])
            return float(1 / frequency) if frequency > 0 else float("inf")
    return float(1 / frequencies[-1])


def fsc_auc(fsc_curve: torch.Tensor) -> torch.Tensor:
    """Clamped area under an FRC/FSC curve, a single-number summary in [0, 1].

    The mean over shells, excluding the DC shell, of ``max(FSC, 0)``. Negative
    correlations count as zero rather than cancelling positive ones.

    Parameters
    ----------
    fsc_curve: torch.Tensor
        ``(..., n_shells)`` FRC/FSC curves.

    Returns
    -------
    auc: torch.Tensor
        ``(..., )`` clamped area under each curve.
    """
    if fsc_curve.shape[-1] < 2:
        raise ValueError("fsc_curve must have at least 2 shells.")
    return fsc_curve[..., 1:].clamp(min=0).mean(dim=-1)
