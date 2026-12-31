"""Closed, roughly spherical shells, also where the segmentation has gaps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial import KDTree
from scipy.special import sph_harm_y

from ._picks import Picks
from ._ridge import find_ridge

DEGREE = 6
SMOOTHNESS = 3e-4


@dataclass(frozen=True)
class _Vesicle:
    centre: np.ndarray
    radius: float
    points: np.ndarray


def pick_vesicles(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    distance: float,
    radii: tuple[float, float],
    height: float = 0.0,
    min_coverage: float = 0.15,
    tolerance: float = 60.0,
    seed: int = 0,
    **options: Any,
) -> Picks:
    """Points spread evenly over whole vesicles or virus-like particles.

    The missing wedge hides the top and bottom of a shell, so a segmentation is often
    only a band around it. Here a sphere is found from the normals of the band, and a
    smooth closed surface is fitted that bridges the gaps. `pick_surface` picks only
    what is segmented, but on any shape.

    Parameters
    ----------
    probabilities : torch.Tensor
        `(d, h, w)` probabilities or mask of membranes or shells.
    pixel_spacing : float
        Angstroms per voxel.
    distance : float
        Between neighbouring picks, in Angstroms.
    radii : tuple[float, float]
        Smallest and largest radius of a shell, in Angstroms.
    height : float
        Move the picks this far outwards from the shell, in Angstroms.
    min_coverage : float
        Fraction of a sphere's directions in which the shell must be segmented.
    tolerance : float
        How far a shell may be from a sphere, in Angstroms.
    seed : int
        Of the random search for spheres.
    **options
        `smoothing`, `threshold` and `min_area`, as in `pick_surface`.

    Returns
    -------
    Picks
        Axes point outwards, and each group is one shell. The score is 1 within 100
        Angstroms of the segmentation and falls off as `100 / distance` beyond.
    """
    points, normals = find_ridge(probabilities, pixel_spacing, **options)
    centre = np.array([s // 2 for s in probabilities.shape])
    points = (points - centre) * pixel_spacing
    vesicles = _find_vesicles(points, normals, radii, tolerance, min_coverage, seed)

    half = centre * pixel_spacing
    parts = []
    for i, vesicle in enumerate(vesicles):
        # a hexagonal pattern has an area of sqrt(3) / 2 * distance^2 per point
        area = 4 * math.pi * (vesicle.radius + height) ** 2
        directions = _sphere(int(area / (distance**2 * math.sqrt(3) / 2)))
        on_shell, axes = _surface(vesicle, _fit_radius(vesicle), directions)
        gap = KDTree(vesicle.points).query(on_shell)[0]
        positions = on_shell + height * axes
        inside = (np.abs(positions) < half).all(axis=1)
        scores = 100 / np.maximum(gap, 100)
        groups = np.full(len(positions), i)
        parts.append([x[inside] for x in (positions, axes, scores, groups)])
    if not parts:
        empty = torch.zeros(0, 3)
        return Picks(empty, empty, torch.zeros(0), torch.zeros(0, dtype=torch.long))
    positions, axes, scores, groups = (
        torch.from_numpy(np.concatenate(x)) for x in zip(*parts, strict=True)
    )
    return Picks(positions.float(), axes.float(), scores.float(), groups.long())


def _find_vesicles(
    points: np.ndarray,
    normals: np.ndarray,
    radii: tuple[float, float],
    tolerance: float,
    min_coverage: float,
    seed: int,
    n_trials: int = 4000,
) -> list[_Vesicle]:
    """Spheres one at a time, by RANSAC on points whose normals meet in the centre.

    Flat membranes and the edges of holes agree with no sphere.
    """
    rng = np.random.default_rng(seed)
    left = np.ones(len(points), dtype=bool)
    vesicles: list[_Vesicle] = []
    misses = 0
    while left.sum() > 200 and misses < 3:
        p, n = points[left], normals[left]
        best = _best_sphere(p, n, radii, tolerance, rng, n_trials)
        if best is None:
            break
        centre, radius = best
        for _ in range(10):
            on = _on_sphere(p, n, centre, radius, tolerance)
            if on.sum() < 50:
                break
            centre, radius = _least_squares_sphere(p[on])
        on = _on_sphere(p, n, centre, radius, tolerance)
        clash = any(
            np.linalg.norm(centre - v.centre) < 0.7 * max(radius, v.radius)
            for v in vesicles
        )
        index = np.flatnonzero(left)
        good = radii[0] < radius < radii[1] and not clash and on.any()
        if good and _coverage(p[on] - centre) >= min_coverage:
            vesicles.append(_Vesicle(centre, radius, p[on]))
            # all of this shell belongs to it, whatever the normals
            away = np.abs(np.linalg.norm(p - centre, axis=1) - radius)
            left[index[away < 1.5 * tolerance]] = False
            misses = 0
        else:
            left[index[on]] = False
            misses += 1
    return vesicles


def _best_sphere(
    p: np.ndarray,
    n: np.ndarray,
    radii: tuple[float, float],
    tolerance: float,
    rng: np.random.Generator,
    n_trials: int,
) -> tuple[np.ndarray, float] | None:
    """The sphere through two points and their normals that most points support."""
    first = rng.integers(len(p), size=n_trials)
    others = rng.integers(len(p), size=(n_trials, 24))
    apart = np.linalg.norm(p[others] - p[first][:, None], axis=-1)
    usable = (apart > 0.8 * radii[0]) & (apart < 1.6 * radii[1])
    second = others[np.arange(n_trials), usable.argmax(axis=1)]
    a, b, u, v = p[first], p[second], n[first], n[second]
    # closest approach of the lines along the two normals
    w, uv = a - b, (u * v).sum(axis=1)
    crossing = usable.any(axis=1) & (1 - uv**2 > 0.05)
    a, b, u, v, w, uv = (x[crossing] for x in (a, b, u, v, w, uv))
    uw, vw, scale = (u * w).sum(axis=1), (v * w).sum(axis=1), 1 - uv**2
    on_a = a + ((uv * vw - uw) / scale)[:, None] * u
    on_b = b + ((vw - uv * uw) / scale)[:, None] * v
    centres = (on_a + on_b) / 2
    ra = np.linalg.norm(a - centres, axis=1)
    rb = np.linalg.norm(b - centres, axis=1)
    good = np.linalg.norm(on_a - on_b, axis=1) < tolerance
    good &= (np.abs(ra - rb) < tolerance) & (ra > radii[0]) & (ra < radii[1])

    some = rng.choice(len(p), min(4000, len(p)), replace=False)
    best, support = None, 0.0
    for centre, radius in zip(centres[good], ((ra + rb) / 2)[good], strict=True):
        # per radius, as a larger sphere has more points in the same field of view
        score = _on_sphere(p[some], n[some], centre, radius, tolerance).sum() / radius
        if score > support:
            best, support = (centre, float(radius)), score
    return best


def _on_sphere(
    p: np.ndarray, n: np.ndarray, centre: np.ndarray, radius: float, tolerance: float
) -> np.ndarray:
    """Points near the sphere with a normal within 25 degrees of radial."""
    out = p - centre
    r = np.maximum(np.linalg.norm(out, axis=1), 1e-6)
    radial = np.abs((out * n).sum(axis=1)) / r > math.cos(math.radians(25))
    return (np.abs(r - radius) < tolerance) & radial


def _least_squares_sphere(p: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.c_[2 * p, np.ones(len(p))]
    x = np.linalg.lstsq(a, (p**2).sum(axis=1), rcond=None)[0]
    return x[:3], math.sqrt(max(x[3] + x[:3] @ x[:3], 0.0))


def _sphere(n: int) -> np.ndarray:
    """`n` evenly spread directions, a Fibonacci spiral."""
    k = np.arange(n) + 0.5
    z, angle = 1 - 2 * k / n, k * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z**2)
    return np.stack([z, r * np.sin(angle), r * np.cos(angle)], axis=-1)


def _coverage(vectors: np.ndarray) -> float:
    """Fraction of directions with a vector within 8 degrees."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    chord = 2 * math.sin(math.radians(8) / 2)
    return float((KDTree(unit).query(_sphere(300))[0] < chord).mean())


def _harmonics(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real spherical harmonics `(n, (DEGREE + 1)^2)`, and the degree of each."""
    polar = np.arccos(np.clip(directions[:, 0], -1, 1))
    azimuth = np.arctan2(directions[:, 1], directions[:, 2])
    columns, degrees = [], []
    for degree in range(DEGREE + 1):
        for order in range(-degree, degree + 1):
            y = sph_harm_y(degree, abs(order), polar, azimuth)
            columns.append(y.real if order >= 0 else y.imag)
            degrees.append(degree)
    return np.stack(columns, axis=-1), np.array(degrees)


def _fit_radius(vesicle: _Vesicle) -> np.ndarray:
    """Harmonic coefficients of the radius, fitted robustly and kept smooth."""
    out = vesicle.points - vesicle.centre
    radius = np.linalg.norm(out, axis=1)
    y, degree = _harmonics(out / radius[:, None])
    penalty = np.diag(SMOOTHNESS * (degree * (degree + 1.0)) ** 2)
    weight = np.ones(len(radius))
    for _ in range(10):
        weighted = (y * weight[:, None]).T / len(radius)
        coefficients = np.linalg.solve(weighted @ y + penalty, weighted @ radius)
        error = radius - y @ coefficients
        scale = 1.4826 * np.median(np.abs(error)) + 1e-6
        weight = np.clip(1 - (error / (4.7 * scale)) ** 2, 0, None) ** 2
    return coefficients


def _surface(
    vesicle: _Vesicle, coefficients: np.ndarray, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Points of the fitted shell in each direction, and its outward normals."""

    def radius(d: np.ndarray) -> np.ndarray:
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        return _harmonics(d)[0] @ coefficients

    other = np.eye(3)[np.abs(directions).argmin(axis=1)]
    e1 = np.cross(directions, other)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    r, step, normals = radius(directions), 1e-3, directions.copy()
    for e in (e1, np.cross(directions, e1)):
        ahead, behind = radius(directions + step * e), radius(directions - step * e)
        normals -= ((ahead - behind) / (2 * step) / r)[:, None] * e
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return vesicle.centre + r[:, None] * directions, normals
