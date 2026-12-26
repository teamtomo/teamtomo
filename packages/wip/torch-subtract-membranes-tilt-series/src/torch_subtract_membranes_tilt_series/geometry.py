"""Membrane geometry from a probability map: midsurface offset, normal, label.

A membrane segmentation is a slab a few voxels thick. Smoothed with a Gaussian
of width sigma, a thin slab becomes a ridge whose cross-section is close to a
Gaussian, so its log is close to a parabola along the normal:

    log p(x + s n) ~ c - s^2 / (2 sigma_eff^2)

The normal n is the eigenvector of the Hessian of log p with the most
negative eigenvalue lam, and one Newton step gives the offset of x from the
ridge (the midsurface) along n:  s = (grad log p . n) / lam, with the
midsurface at x - s n.  This is local
(no skeletonisation, no nearest-neighbour search) and holds out to a few
sigma from the midsurface, which covers the membrane band we model.

The sign of (s, n) from the Hessian is arbitrary per voxel, but the vector
s * n (midsurface -> voxel) is not, so a displacement u of the midsurface
changes the offset to s - n . u whatever the sign.  For signed (asymmetric)
profiles the normals are then oriented consistently along each membrane
(`orient_normals`), so s > 0 is the same side of the bilayer everywhere.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MembraneGeometry:
    """Voxels in the membrane band of a (d, h, w) volume.

    Attributes
    ----------
    voxels: torch.Tensor
        `(n, 3)` long zyx indices of band voxels.
    offset: torch.Tensor
        `(n,)` signed distance from the midsurface along `normal`, in voxels.
    normal: torch.Tensor
        `(n, 3)` unit normal (zyx) of the midsurface. If `oriented`, it
        points to the same side of the membrane everywhere along it (outward
        for closed membranes); otherwise its sign is arbitrary per voxel.
    label: torch.Tensor
        `(n,)` long membrane index in `[0, n_membranes)`.
    n_membranes: int
        Number of membranes (connected components of the mask).
    shape: tuple[int, int, int]
        Shape of the volume the voxels index into.
    oriented: bool
        Whether `normal` and `offset` have a consistent sign.
    """

    voxels: torch.Tensor
    offset: torch.Tensor
    normal: torch.Tensor
    label: torch.Tensor
    n_membranes: int
    shape: tuple[int, int, int]
    oriented: bool = False

    @property
    def midsurface(self) -> torch.Tensor:
        """`(n, 3)` midsurface point of each band voxel (sign-independent)."""
        return self.voxels.float() - self.offset[:, None] * self.normal


def _gaussian_blur_3d(volume: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(3 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, device=volume.device, dtype=volume.dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    # separable conv1d along each axis: conv3d on MPS silently returns wrong
    # values for volumes of a few hundred voxels per side (torch 2.10)
    out = volume
    for dim in range(3):
        moved = out.movedim(dim, -1)
        rows = moved.reshape(-1, 1, moved.shape[-1])
        rows = F.conv1d(
            F.pad(rows, (radius, radius), mode="replicate"), kernel[None, None]
        )
        out = rows.view(moved.shape).movedim(-1, dim)
    return out.contiguous()


def _smallest_eigenvector(hessian: torch.Tensor, init: torch.Tensor) -> torch.Tensor:
    """Eigenvector of the most negative eigenvalue of (n, 3, 3) symmetric matrices.

    Power iteration on (c I - H), with c a Gershgorin bound on the spectrum, so
    it runs on any device (torch.linalg.eigh is not available on MPS).
    """
    c = hessian.abs().sum(dim=-1).amax(dim=-1)[:, None, None]
    shifted = c * torch.eye(3, device=hessian.device) - hessian
    v = F.normalize(init + 1e-3, dim=-1)
    for _ in range(30):
        v = F.normalize((shifted @ v[..., None])[..., 0], dim=-1)
    return v


def membrane_geometry(
    probabilities: torch.Tensor,
    sigma: float = 2.5,
    band_halfwidth: float = 7.0,
    mask_threshold: float = 0.5,
    min_membrane_voxels: int = 2000,
    orient: bool = True,
) -> MembraneGeometry:
    """Find the membrane band, midsurface offsets and normals.

    Parameters
    ----------
    probabilities: torch.Tensor
        `(d, h, w)` membrane probabilities in [0, 1].
    sigma: float
        Width of the Gaussian smoothing, in voxels. It should be at least
        about half the thickness of the segmented slab.
    band_halfwidth: float
        Voxels with `|offset| <= band_halfwidth` are kept.
    mask_threshold: float
        Threshold of `probabilities` that defines the membranes; each
        connected component of the mask is one membrane.
    min_membrane_voxels: int
        Connected components smaller than this are dropped.
    orient: bool
        Orient the normals consistently along each membrane
        (`orient_normals`), as needed for signed profiles.

    Returns
    -------
    geometry: MembraneGeometry
    """
    from scipy import ndimage

    device = probabilities.device
    shape = tuple(probabilities.shape)
    probabilities = probabilities.float()

    # one membrane per connected component of the mask (scipy, on the CPU)
    mask = (probabilities > mask_threshold).cpu().numpy()
    labels_np, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels_np.ravel(), minlength=n + 1)
    keep = sizes >= min_membrane_voxels
    keep[0] = False
    relabel = np.full(n + 1, -1, dtype=np.int64)
    relabel[keep] = np.arange(keep.sum())
    labels = torch.as_tensor(relabel[labels_np], device=device)
    n_membranes = int(keep.sum())

    # log of the smoothed probabilities; candidates are voxels near a ridge
    smoothed = _gaussian_blur_3d(probabilities, sigma)
    log_p = torch.log(smoothed.clamp_min(1e-6))
    peak = smoothed.amax()
    floor = 0.5 * peak * float(np.exp(-0.5 * (band_halfwidth / sigma) ** 2))
    candidate = smoothed > floor
    candidate[[0, -1]] = False
    candidate[:, [0, -1]] = False
    candidate[:, :, [0, -1]] = False
    zyx = torch.nonzero(candidate)

    # gradient and Hessian of log p by central differences at the candidates
    flat = log_p.flatten()
    strides = torch.tensor([shape[1] * shape[2], shape[2], 1], device=device)
    base = zyx @ strides

    def at(offset: tuple[int, int, int]) -> torch.Tensor:
        return flat[base + int(np.dot(offset, strides.cpu().numpy()))]

    eye = np.eye(3, dtype=int)
    centre = at((0, 0, 0))
    grad = torch.stack([(at(eye[i]) - at(-eye[i])) / 2 for i in range(3)], dim=-1)
    hessian = torch.empty((len(zyx), 3, 3), device=device)
    for i in range(3):
        hessian[:, i, i] = at(eye[i]) - 2 * centre + at(-eye[i])
        for j in range(i + 1, 3):
            hij = (
                at(eye[i] + eye[j])
                - at(eye[i] - eye[j])
                - at(-eye[i] + eye[j])
                + at(-eye[i] - eye[j])
            ) / 4
            hessian[:, i, j] = hessian[:, j, i] = hij

    normal = _smallest_eigenvector(hessian, init=grad)
    curvature = torch.einsum("ni,nij,nj->n", normal, hessian, normal)
    offset = (grad * normal).sum(-1) / curvature.clamp_max(-1e-6)

    # each band voxel belongs to the membrane of the nearest mask voxel along
    # its normal: look the label up at the midsurface point x - s n
    midsurface = (zyx.float() - offset[:, None] * normal).round().long()
    for i, n_i in enumerate(shape):
        midsurface[:, i] = midsurface[:, i].clamp(0, n_i - 1)
    label = labels[midsurface[:, 0], midsurface[:, 1], midsurface[:, 2]]

    keep_voxel = (
        (offset.abs() <= band_halfwidth)
        & (curvature < -0.25 / (4 * sigma) ** 2)
        & (label >= 0)
    )
    geometry = MembraneGeometry(
        voxels=zyx[keep_voxel],
        offset=offset[keep_voxel],
        normal=normal[keep_voxel],
        label=label[keep_voxel],
        n_membranes=n_membranes,
        shape=shape,  # type: ignore[arg-type]
    )
    return orient_normals(geometry) if orient else geometry


def orient_normals(
    geometry: MembraneGeometry, max_midsurface_distance: float = 1.5
) -> MembraneGeometry:
    """Flip normals (and offsets) so they agree along each membrane.

    Normal orientation as in surface reconstruction from points (Hoppe et
    al., 1992): neighbouring band voxels (26-connectivity) of the same
    membrane are joined if their midsurface points are within
    `max_midsurface_distance` voxels, which keeps the two sides of a tight
    fold apart. Each edge is weighted by 1 - |n_i . n_j|, and the sign is
    propagated along the minimum spanning tree, so it crosses the most
    reliable edges. Each connected piece is finally flipped so its normals
    point away from its centroid on average: outward for closed membranes,
    arbitrary but consistent for flat sheets.

    Parameters
    ----------
    geometry: MembraneGeometry
        Geometry with arbitrary normal signs.
    max_midsurface_distance: float
        Largest distance between the midsurface points of two neighbouring
        voxels for them to be joined, in voxels.

    Returns
    -------
    geometry: MembraneGeometry
        The same voxels with consistently oriented `normal` and `offset`.
    """
    from scipy import sparse
    from scipy.sparse import csgraph

    g = geometry
    voxels = g.voxels.cpu().numpy()
    normal = g.normal.cpu().numpy().astype(np.float64)
    midsurface = g.midsurface.cpu().numpy()
    label = g.label.cpu().numpy()
    n = len(voxels)

    # neighbours via sorted linear indices (13 half-offsets of 26-connectivity)
    strides = np.array([g.shape[1] * g.shape[2], g.shape[2], 1])
    linear = voxels @ strides
    order = np.argsort(linear)
    sorted_linear = linear[order]
    offsets = [
        np.array(o)
        for o in np.ndindex(3, 3, 3)
        if np.array(o).dot([9, 3, 1]) > 13  # strictly after the centre
    ]
    rows, cols, weights = [], [], []
    for o in offsets:
        target = voxels + (o - 1)
        t_linear = target @ strides
        j = np.searchsorted(sorted_linear, t_linear).clip(max=n - 1)
        found = sorted_linear[j] == t_linear
        i = np.nonzero(found)[0]
        j = order[j[found]]
        close = np.linalg.norm(midsurface[i] - midsurface[j], axis=-1)
        dot = (normal[i] * normal[j]).sum(-1)
        ok = (label[i] == label[j]) & (close <= max_midsurface_distance)
        rows.append(i[ok])
        cols.append(j[ok])
        weights.append(1 - np.abs(dot[ok]) + 1e-6)  # 0 is "no edge" to scipy
    graph = sparse.coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()
    tree = csgraph.minimum_spanning_tree(graph)
    tree = tree + tree.T

    # propagate the sign from a root per piece through the tree: each voxel
    # flips relative to its parent if their normals disagree
    n_pieces, piece = csgraph.connected_components(tree, directed=False)
    parent = np.arange(n)
    roots = np.unique(piece, return_index=True)[1]
    for root in roots:
        visited, predecessors = csgraph.breadth_first_order(
            tree, root, directed=False, return_predecessors=True
        )
        parent[visited[1:]] = predecessors[visited[1:]]
    relative = np.sign((normal * normal[parent]).sum(-1))
    relative[relative == 0] = 1
    # pointer jumping: sign = product of relative flips up to the root
    sign = relative.copy()
    hop = parent.copy()
    while np.any(hop != hop[hop]):
        sign = sign * sign[hop]
        hop = hop[hop]

    # orient each piece outward from its centroid on average
    oriented = normal * sign[:, None]
    centroid = (
        np.stack([np.bincount(piece, midsurface[:, k], n_pieces) for k in range(3)], -1)
        / np.bincount(piece, minlength=n_pieces)[:, None]
    )
    outward = ((midsurface - centroid[piece]) * oriented).sum(-1)
    flip = np.where(np.bincount(piece, outward, n_pieces) < 0, -1.0, 1.0)
    sign = sign * flip[piece]

    sign_t = torch.as_tensor(sign, device=g.normal.device, dtype=g.normal.dtype)
    return MembraneGeometry(
        voxels=g.voxels,
        offset=g.offset * sign_t,
        normal=g.normal * sign_t[:, None],
        label=g.label,
        n_membranes=g.n_membranes,
        shape=g.shape,
        oriented=True,
    )


def _upsample_shift(shape: tuple[int, ...], factor: int) -> torch.Tensor:
    """Fine index of coarse voxel 0 (both grids centred at shape // 2)."""
    return torch.tensor([(factor * n) // 2 - factor * (n // 2) for n in shape])


def upsample_geometry(
    geometry: MembraneGeometry, factor: int, band_halfwidth: float
) -> MembraneGeometry:
    """Geometry on a grid `factor` times finer, from a coarse geometry.

    Each coarse band voxel x is split into `factor**3` fine voxels at
    x + k / factor (k in [0, factor)^3, coarse units), with the offset of
    each from the coarse voxel's tangent plane, s + n . k / factor. Both
    grids are centred at shape // 2, as in the projection.  Use it to model
    membranes at a finer pixel spacing than the segmentation.

    Parameters
    ----------
    geometry: MembraneGeometry
        Coarse geometry. Its band should reach a little past
        `band_halfwidth` so the fine band is complete at its edges.
    factor: int
        Upsampling factor.
    band_halfwidth: float
        Fine voxels with `|offset| <= band_halfwidth` (coarse voxels) are kept.

    Returns
    -------
    geometry: MembraneGeometry
        Fine geometry; voxels, offsets and shape in fine voxels.
    """
    g = geometry
    device = g.voxels.device
    k = torch.stack(
        torch.meshgrid(*[torch.arange(factor, device=device)] * 3, indexing="ij"), -1
    ).reshape(-1, 3)
    shift = _upsample_shift(g.shape, factor).to(device)
    voxels = (factor * g.voxels[:, None] + shift + k).reshape(-1, 3)
    offset = (g.offset[:, None] + (g.normal @ k.T.float()) / factor).reshape(-1)
    normal = g.normal[:, None].expand(-1, len(k), -1).reshape(-1, 3)
    label = g.label[:, None].expand(-1, len(k)).reshape(-1)
    keep = offset.abs() <= band_halfwidth
    return MembraneGeometry(
        voxels=voxels[keep],
        offset=factor * offset[keep],
        normal=normal[keep],
        label=label[keep],
        n_membranes=g.n_membranes,
        shape=tuple(factor * n for n in g.shape),  # type: ignore[arg-type]
        oriented=g.oriented,
    )
