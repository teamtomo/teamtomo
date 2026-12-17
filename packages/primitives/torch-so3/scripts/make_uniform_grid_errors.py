"""Regenerate `src/torch_so3/uniform_grid_errors.json`, the table behind
`uniform_grid_with_max_error`. Takes several minutes on a workstation.

Run from the package directory with `uv run python scripts/make_uniform_grid_errors.py`.
"""  # noqa: D205

import json
import math
from concurrent.futures import ProcessPoolExecutor

import torch

from torch_so3.angular_error import (
    _TABLE_PATH,
    _euler_zyz_to_matrices_zyx,
    _uniform_grid_angles,
    worst_case_angular_error,
)

MAX_SIZE = 1_300_000  # rotations, enough for a worst-case error of 2 degrees
BATCH = 64


def direction_error(n_theta: int) -> float:
    """Measure the largest angle in degrees from any direction to the grid's."""
    directions = _euler_zyz_to_matrices_zyx(_uniform_grid_angles(n_theta, 1))[:, :, 0]
    generator = torch.Generator().manual_seed(0)
    probes = torch.randn(50_000, 3, dtype=torch.float64, generator=generator)
    probes /= probes.norm(dim=-1, keepdim=True)
    cosines = torch.cat([(p @ directions.T).amax(-1) for p in probes.split(1000)])
    return math.degrees(math.acos(cosines.min().item()))


def measure(grid: tuple[int, int]) -> float:
    """Measure a grid's worst-case error in degrees, rounded up to 4 decimals."""
    error = worst_case_angular_error(
        _euler_zyz_to_matrices_zyx(_uniform_grid_angles(*grid))
    )
    return min(math.ceil(error * 1e4) / 1e4, 180.0)


def main() -> None:
    """Measure candidate grids in order of size and keep each new best error."""
    candidates = []
    n_theta = 1
    while (n_directions := len(_uniform_grid_angles(n_theta, 1))) * n_theta < MAX_SIZE:
        s2_error = math.radians(direction_error(n_theta))
        # Coarse grids: every n_psi which could matter. Finer grids: a generous margin
        # around the n_psi / n_theta of 1.4 to 2.9 of the best grids.
        low, high = (1, 45) if n_theta <= 12 else (n_theta, int(3.5 * n_theta))
        for n_psi in range(low, high + 1):
            size = n_directions * n_psi
            # The nearest direction, then the nearest psi: an upper bound on the error.
            # The measured error is at least 0.9 of it, except when n_psi is so small
            # that half a psi step, a lower bound, dominates.
            bound = 2 * math.acos(
                math.cos(s2_error / 2) * math.cos(math.pi / n_psi / 2)
            )
            at_least = max(s2_error, math.pi / n_psi)
            if n_psi >= n_theta:
                at_least = max(at_least, 0.9 * bound)
            if size <= MAX_SIZE:
                candidates.append((size, n_theta, n_psi, math.degrees(at_least)))
        n_theta += 1
    candidates.sort()

    table: list[tuple[int, int, float]] = []
    best = math.inf
    with ProcessPoolExecutor(8) as pool:
        for i in range(0, len(candidates), BATCH):
            batch = [c for c in candidates[i : i + BATCH] if c[3] < best]
            grids = [(n_theta, n_psi) for _, n_theta, n_psi, _ in batch]
            for grid, error in zip(grids, pool.map(measure, grids), strict=True):
                if error < best:
                    best = error
                    table.append((*grid, error))
            print(f"{i + BATCH}/{len(candidates)}: {best} degrees", flush=True)
    rows = ",\n".join(json.dumps(row) for row in table)
    _TABLE_PATH.write_text(f"[\n{rows}\n]\n")


if __name__ == "__main__":
    main()
