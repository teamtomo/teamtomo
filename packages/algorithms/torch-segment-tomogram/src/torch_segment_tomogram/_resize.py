"""Resampling that matches what easymode/Ais do with scikit-image and SciPy.

The networks are sensitive to how the tomogram is resampled to their pixel
spacing, so these reproduce, in torch, the two operations easymode and Ais use:

- :func:`resize`: ``skimage.transform.resize`` with its defaults
  (``mode="reflect"``, ``clip=True``, optional Gaussian anti-aliasing with
  ``sigma = max(0, (factor - 1) / 2)``): a separable Gaussian then
  ``scipy.ndimage.zoom(grid_mode=True)`` with linear or cubic-B-spline
  interpolation in SciPy's ``"mirror"`` boundary mode.
- :func:`zoom_aligned_linear`: ``scipy.ndimage.zoom(order=1, prefilter=False)``,
  i.e. linear interpolation with the corner samples aligned.

All operations are separable and run axis by axis.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence


def mirror_index(index: torch.Tensor, n: int) -> torch.Tensor:
    """Map indices into ``[0, n)`` by whole-sample mirroring (``np.pad`` 'reflect').

    Parameters
    ----------
    index: torch.Tensor
        Integer indices, possibly outside ``[0, n)``.
    n: int
        Length of the axis.

    Returns
    -------
    index: torch.Tensor
        Indices inside ``[0, n)``.
    """
    if n == 1:
        return torch.zeros_like(index)
    period = 2 * (n - 1)
    index = torch.remainder(index, period)
    return torch.where(index >= n, period - index, index)


def reflect_pad(x: torch.Tensor, pad: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Pad the last ``len(pad)`` axes like ``np.pad(mode='reflect')``, any width.

    Parameters
    ----------
    x: torch.Tensor
        Input tensor.
    pad: Sequence[tuple[int, int]]
        ``(before, after)`` for each of the trailing axes.

    Returns
    -------
    padded: torch.Tensor
        Padded tensor.
    """
    first = x.ndim - len(pad)
    for i, (before, after) in enumerate(pad):
        if before == 0 and after == 0:
            continue
        axis = first + i
        n = x.shape[axis]
        index = torch.arange(-before, n + after, device=x.device)
        x = torch.index_select(x, axis, mirror_index(index, n))
    return x


def _along_last(x: torch.Tensor, axis: int) -> torch.Tensor:
    return x.movedim(axis, -1)


def _gaussian_1d(x: torch.Tensor, axis: int, sigma: float) -> torch.Tensor:
    """``scipy.ndimage.gaussian_filter1d(mode='mirror', truncate=4.0)``."""
    radius = int(4.0 * sigma + 0.5)
    if radius == 0:
        return x
    t = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = (kernel / kernel.sum()).to(x)
    y = _along_last(x, axis)
    shape = y.shape
    y = y.reshape(-1, 1, shape[-1])
    y = reflect_pad(y, [(radius, radius)])
    y = F.conv1d(y, kernel.view(1, 1, -1))
    return y.reshape(shape).movedim(-1, axis)


def _bspline3_coefficients(y: torch.Tensor) -> torch.Tensor:
    """Cubic B-spline coefficients along the last axis, 'mirror' boundaries.

    The mirror-extended signal is periodic with period ``2(n - 1)``, so the
    inverse of the B-spline sampling filter ``(z + 4 + 1/z) / 6`` is applied
    exactly in the Fourier domain.
    """
    n = y.shape[-1]
    if n == 1:
        return y
    # float64 FFT; MPS supports neither float64 nor these FFT shapes, use the CPU
    work_device = torch.device("cpu") if y.device.type == "mps" else y.device
    ext = torch.cat([y, y[..., 1 : n - 1].flip(-1)], dim=-1)
    ext = ext.to(work_device).to(torch.float64)
    m = ext.shape[-1]
    omega = 2 * math.pi * torch.fft.rfftfreq(m, device=work_device, dtype=torch.float64)
    response = (4 + 2 * torch.cos(omega)) / 6
    c = torch.fft.irfft(torch.fft.rfft(ext) / response, n=m)
    return c[..., :n].to(y.dtype).to(y.device)


def _zoom_1d(
    x: torch.Tensor, axis: int, n_out: int, order: int, grid_mode: bool
) -> torch.Tensor:
    """``scipy.ndimage.zoom`` along one axis, 'mirror' boundaries."""
    n_in = x.shape[axis]
    if n_in == n_out:
        return x
    # sample coordinates in float64 on the CPU (MPS has no float64)
    out = torch.arange(n_out, dtype=torch.float64)
    if grid_mode:
        coords = (out + 0.5) * (n_in / n_out) - 0.5
    else:
        coords = (
            out * ((n_in - 1) / (n_out - 1)) if n_out > 1 else torch.zeros_like(out)
        )
    y = _along_last(x, axis)
    if order == 1:
        floor = torch.floor(coords)
        t = (coords - floor).to(device=x.device, dtype=x.dtype)
        i0 = mirror_index(floor.long(), n_in).to(x.device)
        i1 = mirror_index(floor.long() + 1, n_in).to(x.device)
        y = y[..., i0] * (1 - t) + y[..., i1] * t
    elif order == 3:
        c = _bspline3_coefficients(y)
        floor = torch.floor(coords)
        t = (coords - floor).to(device=x.device, dtype=x.dtype)
        weights = [
            (1 - t) ** 3 / 6,
            (4 - 6 * t**2 + 3 * t**3) / 6,
            (1 + 3 * t + 3 * t**2 - 3 * t**3) / 6,
            t**3 / 6,
        ]
        base = floor.long()
        y = sum(
            c[..., mirror_index(base + offset, n_in).to(x.device)] * w
            for offset, w in zip((-1, 0, 1, 2), weights, strict=True)
        )  # type: ignore[assignment]
    else:
        raise ValueError(f"interpolation order {order} not supported")
    return y.movedim(-1, axis)


def resize(
    x: torch.Tensor,
    shape: Sequence[int],
    order: int = 1,
    anti_aliasing: bool | None = None,
) -> torch.Tensor:
    """Resize like ``skimage.transform.resize(x, shape, order, anti_aliasing)``.

    Parameters
    ----------
    x: torch.Tensor
        Floating point input; the last ``len(shape)`` axes are resized.
    shape: Sequence[int]
        Output size of the trailing axes.
    order: int
        1 (linear) or 3 (cubic B-spline).
    anti_aliasing: bool | None
        Gaussian pre-filter for downsampled axes. ``None`` (skimage's default)
        enables it if any axis is downsampled.

    Returns
    -------
    resized: torch.Tensor
        Resized tensor, clipped to the input's value range.
    """
    shape = [int(s) for s in shape]
    first = x.ndim - len(shape)
    in_shape = x.shape[first:]
    factors = [i / o for i, o in zip(in_shape, shape, strict=True)]
    if anti_aliasing is None:
        anti_aliasing = any(o < i for i, o in zip(in_shape, shape, strict=True))
    y = x
    if anti_aliasing:
        for i, f in enumerate(factors):
            sigma = max(0.0, (f - 1) / 2)
            if sigma > 1e-15:
                y = _gaussian_1d(y, first + i, sigma)
    for i, n_out in enumerate(shape):
        y = _zoom_1d(y, first + i, n_out, order=order, grid_mode=True)
    if order > 1:
        y = y.clamp(float(x.min()), float(x.max()))
    return y


def zoom_aligned_linear(x: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Linear resize with corners aligned, as ``scipy.ndimage.zoom(order=1)``.

    Parameters
    ----------
    x: torch.Tensor
        Input; the last ``len(shape)`` axes are resized.
    shape: Sequence[int]
        Output size of the trailing axes.

    Returns
    -------
    resized: torch.Tensor
        Resized tensor.
    """
    first = x.ndim - len(shape)
    for i, n_out in enumerate(shape):
        x = _zoom_1d(x, first + i, int(n_out), order=1, grid_mode=False)
    return x
