"""Triangles of the 256 marching cubes cases, derived instead of tabulated.

Corner `i` of a cell is at `(z, y, x) = (i >> 2, i >> 1 & 1, i & 1)`. Edges 0-3 run
along x, 4-7 along y and 8-11 along z, each group ordered by the other two coordinates.
"""

from collections.abc import Iterator
from functools import lru_cache
from itertools import combinations

import torch

MAX_TRIANGLES = 5
EDGES = tuple(
    sorted(
        (
            (i, i + step)
            for step in (1, 2, 4)
            for i in range(8)
            if not i & step
        ),
        key=lambda e: e[1] - e[0],
    )
)  # fmt: skip


def _faces() -> Iterator[list[int]]:
    """The corners of each face, counter-clockwise seen from outside the cell."""
    for axis, (u, v) in ((4, (1, 2)), (2, (4, 1)), (1, (2, 4))):
        ring = [0, u, u + v, v]
        yield [axis + c for c in ring]
        yield ring[::-1]


FACES = tuple(_faces())
EDGE_FACES = tuple(
    frozenset(f for f, ring in enumerate(FACES) if a in ring and b in ring)
    for a, b in EDGES
)


def _loops(case: int) -> list[list[int]]:
    """Closed loops of cut edges, clockwise seen from outside the density."""
    following = {}
    for ring in FACES:
        inside = [bool(case >> corner & 1) for corner in ring]
        cuts = [EDGES.index(tuple(sorted((ring[k], ring[k - 3])))) for k in range(4)]  # type: ignore[arg-type]
        for k in range(4):
            if inside[k] or not inside[k - 3]:
                continue
            # the surface enters this face where the ring goes inside, and leaves
            # where it next goes outside: diagonal corners are kept apart, by the
            # same rule in both cells that share the face, so the surface is closed
            m = (k + 1) % 4
            while inside[(m + 1) % 4]:
                m = (m + 1) % 4
            following[cuts[m]] = cuts[k]
    loops = []
    while following:
        loop = [next(iter(following))]
        while (edge := following.pop(loop[-1])) != loop[0]:
            loop.append(edge)
        loops.append(loop)
    return loops


def _triangulate(loop: list[int]) -> list[tuple[int, int, int]] | None:
    """Cut a loop into triangles without a cut that runs along a face of the cell.

    Such a cut could coincide with one of the neighbouring cell.
    """
    if len(loop) == 3:
        return [(loop[0], loop[1], loop[2])]
    for i, j in combinations(range(len(loop)), 2):
        if j - i < 2 or j - i == len(loop) - 1:
            continue
        if EDGE_FACES[loop[i]] & EDGE_FACES[loop[j]]:
            continue
        parts = _triangulate(loop[i : j + 1]), _triangulate(loop[j:] + loop[: i + 1])
        if parts[0] is not None and parts[1] is not None:
            return parts[0] + parts[1]
    return None


@lru_cache(maxsize=1)
def triangle_table() -> tuple[torch.Tensor, torch.Tensor]:
    """Number of triangles `(256,)` and their edges `(256, 5, 3)`, both int32."""
    count = torch.zeros(256, dtype=torch.int32)
    table = torch.zeros(256, MAX_TRIANGLES, 3, dtype=torch.int32)
    for case in range(256):
        triangles = [t for loop in _loops(case) for t in _triangulate(loop) or []]
        count[case] = len(triangles)
        if triangles:
            table[case, : len(triangles)] = torch.tensor(triangles).flip(-1)
    return count, table
