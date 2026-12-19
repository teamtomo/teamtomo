"""Label-free z-range of the visible sample (lamella or cell).

No network and no training data. Ice and vacuum above and below the sample look
like noise; the sample has texture (membranes, macromolecules) and lateral
density contrast. Each ~500 Å patch of each z-slice is scored against the
quietest slices of the volume, and the z-range is the run of slices where many
patches stand out.

Steps, on a copy binned to at least 20 Å/px:

1. Gold: voxels beyond 5 robust standard deviations of the lowpassed volume,
   dilated by 2 px, are set to the median.
2. The outer 10 % on each lateral side is dropped (reconstruction-edge ring).
3. Features per patch and slice: log texture energy in two bands (difference of
   Gaussians 60/240 Å and 200/800 Å) and lowpassed density (150 Å) minus the
   slice's lateral median. The mean density of a slice is not used: its k_z = 0
   component lies in the missing wedge.
4. Texture features are z-scores against the quietest eighth of the slices in
   each half of the volume, interpolated in z, per patch column; density is a
   two-sided z-score against its own spread. A patch's score is its largest.
5. Profile: share of patches in each slice with score > 3, smoothed in z.
   Runs above floor + 0.4 * (peak - floor) are merged across gaps shorter than
   10 % of the depth, or across gaps that are not visibly emptier than their
   neighbours; the run with the largest area above threshold is the sample.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_SCORE_THRESHOLD = 3.0
_PEAK_FRACTION = 0.4
_GAP_FRACTION = 0.10
_EMPTY_RATIO = 0.8
_MIN_PIXEL_SPACING = 20.0


def _reflect_index(n: int, radius: int, device: torch.device) -> torch.Tensor:
    """Indices that pad a length-n axis by ``radius`` with scipy's 'reflect' mode."""
    idx = torch.arange(-radius, n + radius, device=device) % (2 * n)
    return torch.where(idx >= n, 2 * n - 1 - idx, idx)


def _gaussian_1d(x: torch.Tensor, sigma: float, dim: int) -> torch.Tensor:
    """Gaussian filter along one axis, as ``scipy.ndimage.gaussian_filter1d``."""
    radius = int(4.0 * sigma + 0.5)
    if radius == 0:
        return x
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.sum()
    moved = x.movedim(dim, -1)
    n = moved.shape[-1]
    padded = moved.index_select(-1, _reflect_index(n, radius, x.device))
    flat = padded.reshape(-1, 1, padded.shape[-1])
    out = F.conv1d(flat, kernel.view(1, 1, -1)).reshape(moved.shape)
    return out.movedim(-1, dim)


def _gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    for dim in range(x.ndim):
        x = _gaussian_1d(x, sigma, dim)
    return x


def _dilate_6(mask: torch.Tensor) -> torch.Tensor:
    """One binary dilation with the 6-connected cross (border outside = False)."""
    p = F.pad(mask[None, None].float(), (1, 1, 1, 1, 1, 1))[0, 0].bool()
    return (
        mask
        | p[:-2, 1:-1, 1:-1]
        | p[2:, 1:-1, 1:-1]
        | p[1:-1, :-2, 1:-1]
        | p[1:-1, 2:, 1:-1]
        | p[1:-1, 1:-1, :-2]
        | p[1:-1, 1:-1, 2:]
    )


def _mad(x: torch.Tensor) -> torch.Tensor:
    return 1.4826 * (x - x.median()).abs().median()


def _remove_gold(v: torch.Tensor) -> torch.Tensor:
    lp = _gaussian(v, 1.0)
    m = lp.median()
    bad = (lp - m).abs() > 5 * (_mad(lp) + 1e-9)
    for _ in range(2):
        bad = _dilate_6(bad)
    return torch.where(bad, v.median(), v)


def _patch_mean(e: torch.Tensor, p: int) -> torch.Tensor:
    nz, ny, nx = e.shape
    py, px = max(1, ny // p), max(1, nx // p)
    return e[:, : py * p, : px * p].reshape(nz, py, p, px, p).mean((2, 4))


def _score(v: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-patch anomaly score (z, py, px) and median texture energy per slice."""
    p = max(3, round(500 / spacing))
    feats = []
    for lo, hi in ((60.0, 240.0), (200.0, 800.0)):
        s1 = max(lo / spacing, 0.7)
        s2 = max(hi / spacing, 3 * s1)
        energy = _patch_mean((_gaussian(v, s1) - _gaussian(v, s2)) ** 2, p)
        feats.append(torch.log(_gaussian_1d(energy, 1.0, 0) + 1e-12))
    density = _patch_mean(_gaussian(v, max(150 / spacing, 1.0)), p)
    nz = density.shape[0]
    feats.append(density - density.reshape(nz, -1).quantile(0.5, dim=1).view(-1, 1, 1))

    quiet = feats[0].reshape(nz, -1).quantile(0.5, dim=1)
    half, k = nz // 2, max(2, nz // 8)
    refs = [
        torch.argsort(quiet[:half], stable=True)[:k],
        half + torch.argsort(quiet[half:], stable=True)[:k],
    ]
    z0, z1 = (float(r.double().quantile(0.5)) for r in refs)
    t = (torch.arange(nz, dtype=v.dtype, device=v.device) - z0) / max(z1 - z0, 1.0)
    t = t.clamp(0, 1).view(-1, 1, 1)
    scores = []
    for i, f in enumerate(feats):
        if i == 2:
            scores.append((f / (_mad_zero(f) + 1e-12)).abs())
            continue
        m0, m1 = (_median0(f[r]) for r in refs)
        base = (1 - t) * m0 + t * m1
        resid = torch.cat([f[refs[0]] - m0, f[refs[1]] - m1])
        scores.append((f - base) / (_mad_zero(resid) + 1e-12))
    texture = torch.exp(feats[0]).reshape(nz, -1).quantile(0.5, dim=1)
    return torch.stack(scores).amax(0), texture


def _median0(x: torch.Tensor) -> torch.Tensor:
    """Median over the first axis, averaging the middle pair like numpy."""
    return x.quantile(0.5, dim=0)


def _mad_zero(x: torch.Tensor) -> torch.Tensor:
    """1.4826 * median(|x|), with numpy's median of an even count."""
    return 1.4826 * _big_median(x.abs().ravel())


def _big_median(x: torch.Tensor) -> torch.Tensor:
    s = x.sort().values
    n = s.numel()
    return (s[(n - 1) // 2] + s[n // 2]) / 2


def _runs(above: list[bool]) -> list[list[int]]:
    runs: list[list[int]] = []
    for z, on in enumerate(above):
        if on and runs and runs[-1][1] == z - 1:
            runs[-1][1] = z
        elif on:
            runs.append([z, z])
    return runs


def _sample_run(score: torch.Tensor, texture: torch.Tensor) -> tuple[int, int]:
    nz = score.shape[0]
    frac = (score.reshape(nz, -1) > _SCORE_THRESHOLD).to(score.dtype).mean(1)
    prof = _gaussian_1d(frac, 1.0, 0)
    floor = float(prof.double().quantile(0.10))
    thr = max(floor + _PEAK_FRACTION * (float(prof.max()) - floor), 0.01)
    runs = _runs((prof > thr).tolist())
    if not runs:
        return nz // 2, nz // 2
    gap = max(1, int(_GAP_FRACTION * nz))
    tex = texture.double()

    def med(a: int, b: int) -> float:
        return float(tex[a : b + 1].quantile(0.5))

    merged = [runs[0]]
    for a, b in runs[1:]:
        a0, b0 = merged[-1]
        emptier = med(b0 + 1, a - 1) < _EMPTY_RATIO * min(med(a0, b0), med(a, b))
        if a - b0 <= gap or not emptier:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    excess = (prof - thr).clamp(min=0)
    best = max(merged, key=lambda ab: float(excess[ab[0] : ab[1] + 1].sum()))
    return best[0], best[1]


@torch.no_grad()
def find_sample_z_range(
    tomogram: torch.Tensor, pixel_spacing: float
) -> tuple[int, int]:
    """Z-range of the visible sample, without a network.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram, z first. Tested on unfiltered reconstructions
        at 20-86 Å/px.
    pixel_spacing: float
        Voxel size in Å. Finer tomograms are binned to at least 20 Å/px first.

    Returns
    -------
    z_range: tuple[int, int]
        ``(start, stop)`` such that ``tomogram[start:stop]`` holds the sample.
    """
    if tomogram.ndim != 3:
        raise ValueError(
            f"expected a (d, h, w) tomogram, got shape {tuple(tomogram.shape)}"
        )
    if pixel_spacing <= 0:
        raise ValueError(f"pixel_spacing must be positive, got {pixel_spacing}")
    nz = tomogram.shape[0]
    b = max(1, math.ceil(_MIN_PIXEL_SPACING / pixel_spacing - 1e-6))
    v = tomogram.float()
    if b > 1:
        v = F.avg_pool3d(v[None, None], b)[0, 0]
    v = _remove_gold(v)
    _, ny, nx = v.shape
    v = v[:, ny // 10 : ny - ny // 10, nx // 10 : nx - nx // 10]
    score, texture = _score(v, pixel_spacing * b)
    z0, z1 = _sample_run(score, texture)
    return z0 * b, min(nz, (z1 + 1) * b)
