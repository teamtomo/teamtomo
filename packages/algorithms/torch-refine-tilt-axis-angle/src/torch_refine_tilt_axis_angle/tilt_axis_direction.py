"""Tell the tilt axis from its opposite by the defocus gradient of the tilts."""

import torch
from torch_cryo_image_models import TiltSeries, calculate_defocus_gradient


def resolve_tilt_axis_direction(
    tilt_series: TiltSeries, defocus_gradients: torch.Tensor
) -> tuple[torch.Tensor, float]:
    """Choose between a tilt-axis angle `a` and `a - 180` from measured defocus.

    Common lines (`refine_tilt_axis_angle`) and patch tracking find the tilt
    axis only up to 180 degrees: `a - 180` is the same geometry with the tilt
    angles negated, and fits tracks equally well. The two differ in which side
    of each tilted image is further from focus. This compares the defocus
    gradients measured in the tilt images (e.g. from linear defocus fits,
    `torch_ctf_estimation.models.linear_defocus_gradient_yx`) with those the
    geometry predicts (`torch_cryo_image_models.calculate_defocus_gradient`), which
    `a - 180` negates.

    The two also differ in 3D: `a - 180` fits the same tracks with every point
    inverted through the stage origin, so particle positions and volumes made
    with `a` no longer match. Use this before reconstructing or picking. To keep
    existing tomogram coordinates, also invert the per-series transform::

        t = ts.tomo2stage.clone()
        t[:3] *= -1
        ts.tomo2stage = t

    A `local_shifts` model lives in stage space and has to be inverted as well.

    Parameters
    ----------
    tilt_series : TiltSeries
        The geometry with the candidate tilt-axis angle `a`.
    defocus_gradients : torch.Tensor
        `(n_tilts, 2)` measured gradients along detector `(y, x)`, µm of
        defocus per µm, underfocus positive, measured on images in the tilt
        series' orientation. Rows with a NaN are ignored, so only the
        high tilts, where the gradient is clearest, need measuring.

    Returns
    -------
    tilt_axis_angle : torch.Tensor
        `tilt_series.tilt_axis_angle` as it is, or turned by 180 degrees into
        [-180, 180), whichever the measurements agree with.
    agreement : float
        Cosine similarity, in [0, 1], between the measured gradients and those
        predicted for the returned angle. Near 1 the measurements settle the
        direction; near 0 (a flat specimen, few or low tilts, noisy fits) they
        do not.
    """
    predicted = calculate_defocus_gradient(tilt_series)
    measured = torch.as_tensor(
        defocus_gradients, dtype=predicted.dtype, device=predicted.device
    )
    if measured.shape != predicted.shape:
        raise ValueError(
            f"defocus_gradients must be {tuple(predicted.shape)}, one (y, x) "
            f"gradient per tilt, got shape {tuple(measured.shape)}"
        )
    valid = torch.isfinite(measured).all(dim=-1)
    if not valid.any():
        raise ValueError("defocus_gradients has no finite row")
    predicted, measured = predicted[valid], measured[valid]
    norms = predicted.norm() * measured.norm()
    if norms == 0:
        raise ValueError(
            "no defocus gradient to compare: the measured tilts are untilted or "
            "their measured gradients are zero"
        )
    similarity = float((predicted * measured).sum() / norms)
    angle = tilt_series.tilt_axis_angle
    if similarity < 0:
        angle = torch.remainder(angle, 360.0) - 180.0
    return angle, abs(similarity)
