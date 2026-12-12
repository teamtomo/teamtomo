"""Covering radius of sets of rotations: the worst-case angular error of a grid."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from torch_so3.uniform_so3_sampling import get_uniform_euler_angles

_TABLE_PATH = Path(__file__).with_name("covering_radii.json")


def covering_radius(
    rotation_matrices: torch.Tensor, n_probes: int = 200_000, seed: int = 0
) -> float:
    """Measure the covering radius of a set of rotations.

    The covering radius is the largest angular distance from any rotation in SO(3) to
    its nearest rotation in the set, i.e. the worst-case error of an exhaustive search
    over the set. It is larger than half the angular step of a grid.

    It is measured by finding the distance from uniformly random probe rotations to
    the set, then moving the worst probes uphill. The result is therefore a lower bound
    on the true covering radius, typically within 0.1% of it.

    Parameters
    ----------
    rotation_matrices : torch.Tensor
        `(..., 3, 3)` rotation matrices. The result is the same for matrices acting on
        zyx and xyz coordinates. The measurement runs on the CPU.
    n_probes : int, optional
        Number of random probe rotations. Default is 200,000.
    seed : int, optional
        Seed for the random probes. Default is 0.

    Returns
    -------
    float
        The covering radius in degrees.
    """
    if rotation_matrices.ndim < 2 or rotation_matrices.shape[-2:] != (3, 3):
        raise ValueError(
            "rotation_matrices must have shape (..., 3, 3), "
            f"got {tuple(rotation_matrices.shape)}."
        )
    if rotation_matrices.numel() == 0:
        raise ValueError("rotation_matrices must contain at least one rotation.")
    if n_probes < 1:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}.")

    matrices = rotation_matrices.detach().cpu().to(torch.float64).reshape(-1, 3, 3)
    quaternions = Rotation.from_matrix(matrices.numpy()).as_quat()
    # q and -q are the same rotation
    tree = cKDTree(np.concatenate([quaternions, -quaternions]))

    def distance_to_set(q: np.ndarray) -> np.ndarray:
        """Angle in radians from unit quaternions to the nearest rotation in the set."""
        chord, _ = tree.query(q, workers=-1)
        return np.asarray(4 * np.arcsin(np.clip(chord / 2, 0, 1)))

    # Normalised Gaussian 4-vectors are uniformly distributed rotations
    rng = np.random.default_rng(seed)
    probes = _normalise(rng.normal(size=(n_probes, 4)))
    distances = distance_to_set(probes)

    # Polish the worst probes: random uphill steps of shrinking size
    worst = np.argsort(distances)[-512:]
    probes, distances = probes[worst], distances[worst]
    step = 0.05 * distances.max()
    for _ in range(100):
        trial = _normalise(probes + step * rng.normal(size=probes.shape))
        trial_distances = distance_to_set(trial)
        uphill = trial_distances > distances
        probes[uphill] = trial[uphill]
        distances[uphill] = trial_distances[uphill]
        step *= 0.9
    return math.degrees(distances.max())


def grid_for_covering_radius(rho: float) -> torch.Tensor:
    """Get the smallest uniform SO(3) grid with a covering radius of at most `rho`.

    Every rotation in SO(3) is within `rho` degrees of a rotation in the grid.

    Candidates are the full `get_uniform_euler_angles` grids with the "uniform" base
    grid whose `theta_step` divides 180 degrees and whose `psi_step` divides 360 degrees
    a whole number of times. Their covering radii were measured in advance, see
    `covering_radius`. HEALPix base grids are not considered: the best are at most
    about 6% smaller, and they are not available on Windows.

    Parameters
    ----------
    rho : float
        Largest acceptable covering radius in degrees.

    Returns
    -------
    torch.Tensor
        `(N, 3, 3)` rotation matrices which act on zyx column vectors, equal to
        `Rz(phi) @ Ry(theta) @ Rz(psi)`, with dtype float64.
    """
    for n_theta, n_psi, radius in _load_table():
        if radius <= rho:
            return _euler_zyz_to_matrices_zyx(_uniform_grid_angles(n_theta, n_psi))
    raise ValueError(
        f"rho must be at least {_load_table()[-1][2]} degrees, the covering radius of "
        f"the finest tabulated grid, got {rho}."
    )


def _normalise(q: np.ndarray) -> np.ndarray:
    return np.asarray(q / np.linalg.norm(q, axis=-1, keepdims=True))


@lru_cache(maxsize=1)
def _load_table() -> list[tuple[int, int, float]]:
    """Load `(n_theta, n_psi, covering radius)` of grids in order of increasing size.

    Each grid has a smaller covering radius than every smaller grid, so the first one
    which meets a target is the smallest. Written by `scripts/make_covering_table.py`.
    """
    return [
        (int(t), int(p), float(r)) for t, p, r in json.loads(_TABLE_PATH.read_text())
    ]


def _uniform_grid_angles(n_theta: int, n_psi: int) -> torch.Tensor:
    """Get the grid with `theta_step = 180 / n_theta` and `psi_step = 360 / n_psi`."""
    # Lengthen the steps very slightly so that rounding cannot add a repeated endpoint
    return get_uniform_euler_angles(
        theta_step=180 / n_theta * (1 + 1e-12),
        psi_step=360 / n_psi * (1 + 1e-12),
        base_grid_method="uniform",
    )


def _euler_zyz_to_matrices_zyx(euler_angles: torch.Tensor) -> torch.Tensor:
    """Convert `(N, 3)` ZYZ angles in degrees to matrices acting on zyx vectors."""
    phi, theta, psi = torch.deg2rad(euler_angles).unbind(dim=-1)
    (c1, s1), (c2, s2), (c3, s3) = ((a.cos(), a.sin()) for a in (phi, theta, psi))
    # Rz(phi) @ Ry(theta) @ Rz(psi) with rows and columns in zyx order
    elements = [
        c2, s2 * s3, -s2 * c3,
        s1 * s2, c1 * c3 - s1 * c2 * s3, c1 * s3 + s1 * c2 * c3,
        c1 * s2, -s1 * c3 - c1 * c2 * s3, -s1 * s3 + c1 * c2 * c3,
    ]  # fmt: skip
    return torch.stack(elements, dim=-1).reshape(-1, 3, 3)
