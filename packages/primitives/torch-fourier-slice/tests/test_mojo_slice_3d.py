"""Tests for the Mojo-backed central-slice kernels.

The Mojo kernels work in rfft layout with DC at the origin. We validate them
against the package's own ``extract_central_slices_rfft_3d`` /
``insert_central_slices_rfft_3d`` (fftshifted rfft layout) -- the same operations
differing only by an ``fftshift`` of the non-redundant dims, so within the
Nyquist band they must agree.
"""

import numpy as np
import pytest
import torch
from _classic import (
    extract_central_slices_rfft_3d as canonical_extract_central_slices_rfft_3d,
)
from _classic import (
    insert_central_slices_rfft_3d as canonical_insert_central_slices_rfft_3d,
)
from _ops import BACKENDS


def _linear_grad_ratio_ok(loss_fn, param, n=4, scale=0.05, tol=2e-2):
    """For an R-linear loss, the autograd grad must predict the loss change exactly."""
    L = loss_fn(param)
    L.backward()
    g = param.grad.clone()
    torch.manual_seed(123)
    ok = True
    for _ in range(n):
        delta = torch.randn_like(param) * scale
        with torch.no_grad():
            dA = (loss_fn(param.detach() + delta) - L.detach()).item()
        dP = torch.real(torch.sum(torch.conj(g) * delta)).item()
        ok = ok and (dA == 0 or abs(dP / dA - 1) < tol)
    return ok


def _rfft_layouts(volume: torch.Tensor):
    """Return (rfft, rfft_shifted) for a real cubic volume.

    rfft         : rfft with DC at origin (unshifted)  -- this package's layout
    rfft_shifted : fftshifted on z/y (DC centered)     -- the classic layout
    """
    v = torch.fft.fftshift(volume, dim=(-3, -2, -1))
    full = torch.fft.rfftn(v, dim=(-3, -2, -1))
    rfft_shifted = torch.fft.fftshift(full, dim=(-3, -2))
    rfft = torch.fft.ifftshift(rfft_shifted, dim=(-3, -2)).contiguous()
    return rfft, rfft_shifted


def _radius_mask(boxsize: int, fftfreq_max: float) -> torch.Tensor:
    """Boolean (H, W//2+1) mask of rfft pixels with |k| <= fftfreq_max."""
    h = torch.fft.fftshift(torch.fft.fftfreq(boxsize))  # matches teamtomo h-fftshift
    w = torch.fft.rfftfreq(boxsize)
    ky, kx = torch.meshgrid(h, w, indexing="ij")
    return (ky**2 + kx**2).sqrt() <= fftfreq_max


@pytest.mark.parametrize("backend", BACKENDS)
def test_identity_exact_in_band(backend):
    """Identity rotation needs no interpolation -> in-band agreement is exact.

    (The Nyquist edge is covered in ``test_nyquist_edge.py``.)
    """
    torch.manual_seed(0)
    d = 32
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, shifted = _rfft_layouts(volume)

    rot = torch.eye(3).reshape(1, 3, 3)
    ref = canonical_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot
    )
    out = backend.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot, fftfreq_max=1.0
    )
    out_shifted = torch.fft.fftshift(out, dim=-2)

    mask = _radius_mask(d, fftfreq_max=0.45)
    assert torch.allclose(out_shifted[:, mask], ref[:, mask], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_matches_teamtomo_within_nyquist(backend):
    """Random rotations agree with teamtomo inside the Nyquist circle."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 32
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, shifted = _rfft_layouts(volume)

    rot = torch.tensor(
        Rotation.random(8, random_state=2).as_matrix(), dtype=torch.float32
    )
    ref = canonical_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot
    )
    out = backend.extract_central_slices_rfft_3d(
        rfft, rotation_matrices=rot
    )  # (1, 8, d, d//2+1)
    out_shifted = torch.fft.fftshift(out, dim=-2)

    mask = _radius_mask(d, fftfreq_max=0.4)  # stay clear of the out-of-band corners
    diff = (out_shifted - ref).abs()[:, mask]
    scale = ref.abs()[:, mask].mean()
    assert diff.max() < 1e-2 * scale.clamp(min=1.0) + 1e-3
    assert diff.mean() < 1e-4 * scale.clamp(min=1.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shifts_apply_phase_ramp(backend):
    """A 2D shift must apply the expected Fourier phase ramp."""
    torch.manual_seed(1)
    d = 16
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, _ = _rfft_layouts(volume)
    rot = torch.eye(3).reshape(1, 3, 3)

    no_shift = backend.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot
    )
    shift = torch.tensor([[[2.0, -3.0]]])  # (1, 1, 2) xy
    with_shift = backend.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot, shifts_2d=shift, yx_shifts=True
    )

    # Build the expected phase ramp: phase = -2pi/box * (ky*sx + kx*sy)
    ky = torch.fft.fftfreq(d)[:, None] * d  # rfft-ordered cycles (DC at origin)
    kx = torch.fft.rfftfreq(d)[None, :] * d
    phase = -2.0 * np.pi / d * (ky * shift[0, 0, 0] + kx * shift[0, 0, 1])
    ramp = torch.complex(torch.cos(phase), torch.sin(phase))
    assert torch.allclose(with_shift[0], no_shift[0] * ramp, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_forward_projection_gradient(backend):
    """Autograd grad of the forward projection (adjoint scatter) is exact."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    rot = torch.tensor(
        Rotation.random(5, random_state=1).as_matrix(), dtype=torch.float32
    ).unsqueeze(0)
    cut = 0.25  # interior samples (avoids the boundary clamp/drop asymmetry)
    w = torch.randn(1, 5, d, d // 2 + 1, dtype=torch.complex64)

    def loss(rec):
        proj = backend.extract_central_slices_rfft_3d(
            rec, zyx_matrices=True, rotation_matrices=rot, fftfreq_max=cut
        )
        return torch.real(torch.sum(torch.conj(w) * proj))

    rec = torch.randn(d, d, d // 2 + 1, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, rec)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backprojection_matches_teamtomo_within_nyquist(backend):
    """The 2D->3D insertion agrees with the canonical kernel inside the band.

    Slices are the rfft of real images, so they carry the Hermitian symmetry
    both kernels assume on the kx=0 plane. The DC voxel is excluded: it picks up
    an (unphysical) imaginary part from neighbouring samples splatting onto it,
    and the two kernels distribute that differently.
    """
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    P = 6
    fftfreq_max = 0.4
    rot = torch.tensor(
        Rotation.random(P, random_state=1).as_matrix(), dtype=torch.float32
    )
    images = torch.randn(P, d, d, dtype=torch.float32)
    proj = torch.fft.rfftn(images, dim=(-2, -1))  # Hermitian, DC at origin

    mine, mine_w = backend.insert_central_slices_rfft_3d(
        proj,
        (d,) * 3,
        rotation_matrices=rot,
        weights=torch.ones_like(proj, dtype=torch.float32),
        fftfreq_max=fftfreq_max,
    )
    ref, ref_w = canonical_insert_central_slices_rfft_3d(
        image_rfft=torch.fft.fftshift(proj, dim=-2),  # canonical: DC centred on h
        volume_shape=(d, d, d),
        rotation_matrices=rot,
        fftfreq_max=fftfreq_max,
    )
    ref = torch.fft.ifftshift(ref, dim=(-3, -2))  # canonical -> DC at origin
    ref_w = torch.fft.ifftshift(ref_w, dim=(-3, -2))
    assert mine.shape == ref.shape

    kz = torch.fft.fftfreq(d)[:, None, None]
    ky = torch.fft.fftfreq(d)[None, :, None]
    kx = torch.fft.rfftfreq(d)[None, None, :]
    in_band = (kz**2 + ky**2 + kx**2).sqrt() < 0.3
    in_band[0, 0, 0] = False  # DC, see docstring

    scale = ref[in_band].abs().mean()
    assert (mine - ref).abs()[in_band].max() < 5e-3 * scale
    # the accumulated density (weights of ones) must match closely everywhere
    assert torch.allclose(mine_w[in_band], ref_w[in_band], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backprojection_gradient_and_weights(backend):
    """Backprojection grad (exact adjoint = forward projection) and weight output."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    P = 6
    dh = d // 2 + 1
    rot = torch.tensor(
        Rotation.random(P, random_state=1).as_matrix(), dtype=torch.float32
    ).unsqueeze(0)
    cut = 0.25
    w_func = torch.randn(d, d, dh, dtype=torch.complex64)

    def loss(p):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            p, (d,) * 3, zyx_matrices=True, rotation_matrices=rot, fftfreq_max=cut
        )
        return torch.real(torch.sum(torch.conj(w_func) * dvol))

    proj = torch.randn(P, d, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, proj)

    # weight accumulation returns a matching real volume
    weights = torch.rand(P, d, dh, dtype=torch.float32)
    data_vol, weight_vol = backend.insert_central_slices_rfft_3d(
        proj.detach(),
        (d,) * 3,
        zyx_matrices=True,
        rotation_matrices=rot,
        weights=weights,
    )
    assert weight_vol is not None
    assert weight_vol.shape == data_vol.shape
    assert weight_vol.dtype == torch.float32
    # no weights -> the weight volume of unit weights
    _, unit_w = backend.insert_central_slices_rfft_3d(
        proj.detach(), (d,) * 3, zyx_matrices=True, rotation_matrices=rot
    )
    _, ones_w = backend.insert_central_slices_rfft_3d(
        proj.detach(),
        (d,) * 3,
        zyx_matrices=True,
        rotation_matrices=rot,
        weights=torch.ones(weights.shape),
    )
    assert torch.allclose(unit_w, ones_w)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rfft_layer_rank_single_and_multichannel(backend):
    """rfft-layer extract/insert: single (squeeze) vs multichannel (transpose)."""

    torch.manual_seed(0)
    d, P, bv = 24, 5, 3
    dh = d // 2 + 1
    rot = _rand_rot(P, 1)  # (P, 3, 3) -- shared poses
    vols = torch.randn(bv, d, d, dh, dtype=torch.complex64)

    # single extract: (d, h, w) -> (P, h, w)
    s0 = backend.extract_central_slices_rfft_3d(vols[0], rot)
    assert s0.shape == (P, d, dh)

    # multichannel, shared poses: (bv, d, h, w) -> (P, bv, h, w)
    sm = backend.extract_central_slices_rfft_3d_multichannel(vols, rot)
    assert sm.shape == (P, bv, d, dh)
    for i in range(bv):
        assert torch.allclose(
            sm[:, i], backend.extract_central_slices_rfft_3d(vols[i], rot)
        )

    # multichannel, per-volume poses: rotations (bv, P, 3, 3)
    rots_pv = torch.stack([_rand_rot(P, i + 1) for i in range(bv)])
    smp = backend.extract_central_slices_rfft_3d_multichannel(vols, rots_pv)
    assert smp.shape == (P, bv, d, dh)
    for i in range(bv):
        ref = backend.extract_central_slices_rfft_3d(vols[i], rots_pv[i])
        assert torch.allclose(smp[:, i], ref, atol=1e-5)  # float32 rounding

    # single insert: (P, h, w) -> (d, h, w)
    imgs = torch.randn(P, d, dh, dtype=torch.complex64)
    v0, w0 = backend.insert_central_slices_rfft_3d(imgs, (d,) * 3, rot)
    assert v0.shape == w0.shape == (d, d, dh)

    # multichannel insert: (P, bv, h, w) -> (bv, d, h, w)
    imgs_m = torch.randn(P, bv, d, dh, dtype=torch.complex64)
    vm, wm = backend.insert_central_slices_rfft_3d_multichannel(imgs_m, (d,) * 3, rot)
    assert vm.shape == wm.shape == (bv, d, d, dh)
    for i in range(bv):
        vi, _ = backend.insert_central_slices_rfft_3d(imgs_m[:, i], (d,) * 3, rot)
        assert torch.allclose(vm[i], vi)

    # gradients flow through the rank adaptation (squeeze / transpose)
    v = vols[0].clone().requires_grad_(True)
    backend.extract_central_slices_rfft_3d(v, rot).abs().pow(2).sum().backward()
    assert v.grad is not None and v.grad.shape == vols[0].shape


@pytest.mark.parametrize("backend", BACKENDS)
def test_invalid_interpolation_raises(backend):
    """An unknown interpolation name is rejected."""
    vol = torch.randn(8, 8, 8)
    rfft, _ = _rfft_layouts(vol)
    with pytest.raises(ValueError, match="interpolation"):
        backend.extract_central_slices_rfft_3d(
            rfft,
            zyx_matrices=True,
            rotation_matrices=torch.eye(3).reshape(1, 3, 3),
            interpolation="nope",
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_is_more_accurate_than_linear(backend):
    """Tricubic interpolation beats trilinear against an exact ground truth.

    The rfft of an isotropic blob is itself isotropic, so its exact central slice
    is the *same* for every rotation -- and the identity rotation samples the
    volume on integer coordinates, i.e. with no interpolation at all. That makes
    the identity slice an exact reference, and any deviation of a rotated slice
    from it pure interpolation error.
    """
    from scipy.spatial.transform import Rotation

    d = 48
    axis = torch.arange(d, dtype=torch.float32) - d // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    volume = torch.exp(-(zz**2 + yy**2 + xx**2) / (2 * 3.0**2))
    rfft, _ = _rfft_layouts(volume)
    cutoff = 0.25  # stay well inside the band, away from the boundary clamp

    truth = backend.extract_central_slices_rfft_3d(
        rfft,
        zyx_matrices=True,
        rotation_matrices=torch.eye(3).reshape(1, 3, 3),
        fftfreq_max=cutoff,
    )[0]
    rotations = torch.tensor(
        Rotation.random(8, random_state=5).as_matrix(), dtype=torch.float32
    )

    errors = {}
    for interpolation in ("linear", "cubic"):
        out = backend.extract_central_slices_rfft_3d(
            rfft,
            zyx_matrices=True,
            rotation_matrices=rotations,
            fftfreq_max=cutoff,
            interpolation=interpolation,
        )
        errors[interpolation] = (out - truth[None]).abs().mean()

    scale = truth.abs().mean()
    assert errors["cubic"] < 0.01 * scale
    assert 3 * errors["cubic"] < errors["linear"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_gradients(backend):
    """Tricubic forward and backprojection gradients are exact."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    dh = d // 2 + 1
    P = 5
    rot = torch.tensor(
        Rotation.random(P, random_state=1).as_matrix(), dtype=torch.float32
    ).unsqueeze(0)
    cut = 0.25

    wf = torch.randn(P, d, dh, dtype=torch.complex64)
    wv = torch.randn(d, d, dh, dtype=torch.complex64)

    def forward_loss(rec):
        proj = backend.extract_central_slices_rfft_3d(
            rec,
            zyx_matrices=True,
            rotation_matrices=rot,
            fftfreq_max=cut,
            interpolation="cubic",
        )
        return torch.real(torch.sum(torch.conj(wf) * proj))

    def backproject_loss(proj):
        vol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            fftfreq_max=cut,
            interpolation="cubic",
        )
        return torch.real(torch.sum(torch.conj(wv) * vol))

    rec = torch.randn(d, d, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(forward_loss, rec)
    proj = torch.randn(P, d, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(backproject_loss, proj)


def _fd_ratio(loss_fn, param, eps, seed=0):
    """|autograd directional deriv / central-difference - 1| for a real param."""
    loss_fn(param).backward()
    g = param.grad.clone()
    torch.manual_seed(seed)
    direction = torch.randn_like(param)
    with torch.no_grad():
        plus = loss_fn(param.detach() + eps * direction).item()
        minus = loss_fn(param.detach() - eps * direction).item()
    fd = (plus - minus) / (2 * eps)
    pred = torch.sum(g * direction).item()
    return abs(pred) if abs(fd) < 1e-5 else abs(pred / fd - 1)


def _rand_rot(n, seed):
    from scipy.spatial.transform import Rotation

    return torch.tensor(
        Rotation.random(n, random_state=seed).as_matrix(), dtype=torch.float32
    )


def _herm_projection(n, box, seed):
    """A physically valid (Hermitian) rfft projection stack: the rfft of a real
    image. Backprojection assumes Hermitian input (it skips the redundant rfft
    half), so shift gradients are only exact for such projections -- an arbitrary
    complex ``randn`` stack is not a valid projection and breaks that assumption.
    """
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(n, box, box, generator=g)
    return torch.fft.rfftn(img, dim=(-2, -1)).contiguous()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_forward_pose_gradients(backend, interp):
    """Forward-projection gradients w.r.t. rotations and shifts (finite difference)."""
    torch.manual_seed(0)
    d, P = 20, 3
    cut = 0.25  # interior samples (avoids the boundary clamp/drop asymmetry)
    vol = torch.randn(d, d, d // 2 + 1, dtype=torch.complex64)
    rot0 = _rand_rot(P, 1).unsqueeze(0)
    sh0 = torch.randn(1, P, 2) * 0.5
    target = torch.randn(P, d, d // 2 + 1, dtype=torch.complex64)

    def proj_loss(rot, sh):
        p = backend.extract_central_slices_rfft_3d(
            vol,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation=interp,
            yx_shifts=True,
        )
        return ((p - target).abs() ** 2).sum()

    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: proj_loss(r, None), rot, eps=3e-4) < 5e-2

    shift = sh0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: proj_loss(rot0, s), shift, eps=1e-3) < 3e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_backprojection_pose_and_weight_gradients(backend, interp):
    """Backprojection gradients w.r.t. rotations, shifts and weights (finite diff)."""
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    proj = _herm_projection(P, d, 7)  # Hermitian: a valid projection stack
    rot0 = _rand_rot(P, 1).unsqueeze(0)
    sh0 = torch.randn(1, P, 2) * 0.5
    wts0 = torch.rand(P, d, dh)
    data_t = torch.randn(d, d, dh, dtype=torch.complex64)
    weight_t = torch.randn(d, d, dh)

    def data_loss(rot, sh):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation=interp,
            yx_shifts=True,
        )
        return ((dvol - data_t).abs() ** 2).sum()

    def weight_loss(wts):
        _, wvol = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot0,
            weights=wts,
            fftfreq_max=cut,
            interpolation=interp,
        )
        return ((wvol - weight_t) ** 2).sum()

    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: data_loss(r, None), rot, eps=3e-4) < 5e-2

    shift = sh0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: data_loss(rot0, s), shift, eps=1e-3) < 3e-2

    wts = wts0.clone().requires_grad_(True)
    assert _fd_ratio(weight_loss, wts, eps=1e-3) < 2e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("flip_sign", [False, True])
def test_ewald_curvature_matches_teamtomo(backend, flip_sign):
    """The canonical Ewald arguments bend the slice exactly as teamtomo does."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 32
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, shifted = _rfft_layouts(volume)
    rot = torch.tensor(
        Rotation.random(8, random_state=2).as_matrix(), dtype=torch.float32
    )
    # a tiny pixel size makes the curvature large enough to matter at d = 32
    ewald = {
        "apply_ewald_curvature": True,
        "ewald_voltage_kv": 200.0,
        "ewald_flip_sign": flip_sign,
        "ewald_px_size": 0.02,
    }
    ref = canonical_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot, **ewald
    )
    flat = canonical_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot
    )
    out = backend.extract_central_slices_rfft_3d(rfft, rotation_matrices=rot, **ewald)
    out_shifted = torch.fft.fftshift(out, dim=-2)

    mask = _radius_mask(d, fftfreq_max=0.3)  # curved slice must stay in band
    # teamtomo zeroes the DC pixel for some rotations when the curvature is on
    mask[d // 2, 0] = False
    scale = ref.abs()[:, mask].mean()
    assert (flat - ref).abs()[:, mask].mean() > 0.1 * scale  # not vacuous
    diff = (out_shifted - ref).abs()[:, mask]
    assert diff.max() < 1e-2 * scale.clamp(min=1.0) + 1e-3
    assert diff.mean() < 1e-4 * scale.clamp(min=1.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_ewald_curvature_gradients(backend, interp):
    """Ewald curvature bends the slice; FD-check the now-active z-column Jacobian.

    A flat slice leaves the rotation's z-input column with zero gradient; a
    Ewald curvature gives every pixel a z-offset, so that column
    becomes active in both the forward and backprojection pose-gradient kernels.
    """
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    ewald = {"apply_ewald_curvature": True, "ewald_px_size": 0.025}
    vol = torch.randn(d, d, dh, dtype=torch.complex64)
    rot0 = _rand_rot(P, 1).unsqueeze(0)
    sh0 = torch.randn(1, P, 2) * 0.5
    target = torch.randn(P, d, dh, dtype=torch.complex64)
    proj = torch.randn(P, d, dh, dtype=torch.complex64)
    data_t = torch.randn(d, d, dh, dtype=torch.complex64)

    # curvature must actually change the projection (otherwise the test is vacuous)
    flat = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=rot0,
        fftfreq_max=cut,
        interpolation=interp,
    )
    curved = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=rot0,
        fftfreq_max=cut,
        interpolation=interp,
        **ewald,
    )
    assert not torch.allclose(flat, curved, atol=1e-4)

    def proj_loss(rot, sh):
        p = backend.extract_central_slices_rfft_3d(
            vol,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation=interp,
            **ewald,
            yx_shifts=True,
        )
        return ((p - target).abs() ** 2).sum()

    def data_loss(rot):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            fftfreq_max=cut,
            interpolation=interp,
            **ewald,
        )
        return ((dvol - data_t).abs() ** 2).sum()

    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: proj_loss(r, None), rot, eps=3e-4) < 5e-2

    shift = sh0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: proj_loss(rot0, s), shift, eps=1e-3) < 3e-2

    rot_b = rot0.clone().requires_grad_(True)
    assert _fd_ratio(data_loss, rot_b, eps=3e-4) < 5e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_shifts_3d_gradients(backend, interp):
    """3D (zyx, pre-rotation) shift: forward equivalence, grads, rotation coupling."""
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    vol = torch.randn(d, d, dh, dtype=torch.complex64)
    rot0 = _rand_rot(P, 1).unsqueeze(0)
    target = torch.randn(P, d, dh, dtype=torch.complex64)
    proj = _herm_projection(P, d, 1)  # Hermitian: a valid projection stack
    data_t = torch.randn(d, d, dh, dtype=torch.complex64)
    s3_0 = torch.randn(1, P, 3) * 0.5

    # at identity rotation (no oversampling) a zyx shift (0, ty, tx) applies the
    # same phase ramp to the same samples as the 2D yx shift (ty, tx).
    eye = torch.eye(3).reshape(1, 1, 3, 3).expand(1, P, 3, 3).contiguous()
    s2 = torch.randn(1, P, 2)
    s3 = torch.zeros(1, P, 3)
    s3[..., 1:] = s2
    a = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=eye,
        shifts_2d=s2,
        interpolation=interp,
        yx_shifts=True,
    )
    b = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=eye,
        shifts_3d=s3,
        interpolation=interp,
        zyx_shifts=True,
    )
    assert torch.allclose(a, b, atol=1e-4)

    def proj_loss(rot, s3d):
        p = backend.extract_central_slices_rfft_3d(
            vol,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_3d=s3d,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_shifts=True,
        )
        return ((p - target).abs() ** 2).sum()

    s3v = s3_0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: proj_loss(rot0, s), s3v, eps=3e-3) < 3e-2

    # rotation grad with a 3D shift active -> exercises the coupling term, both
    # for the forward projection and (below) for the backprojection.
    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: proj_loss(r, s3_0), rot, eps=3e-4) < 5e-2

    def data_loss(rot, s3d):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_3d=s3d,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_shifts=True,
        )
        return ((dvol - data_t).abs() ** 2).sum()

    rotb = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: data_loss(r, s3_0), rotb, eps=3e-4) < 5e-2
    s3vb = s3_0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: data_loss(rot0, s), s3vb, eps=3e-3) < 3e-2


@pytest.mark.parametrize("backend", BACKENDS)
def test_output_shape_and_batching(backend):
    """Multi-volume / per-volume poses and custom output_shape (pose-major out)."""

    torch.manual_seed(2)
    d = 16
    vols = torch.randn(2, d, d, d, dtype=torch.float32)
    # (bv=2, d, d, d//2+1)
    rfft = torch.stack([_rfft_layouts(v)[0] for v in vols])

    rot = torch.eye(3).reshape(1, 1, 3, 3).repeat(2, 3, 1, 1)  # (bv=2, P=3, 3, 3)
    out = backend.extract_central_slices_rfft_3d_multichannel(rfft, rot)
    assert out.shape == (3, 2, d, d // 2 + 1)  # (P, bv, h, w)
    assert out.is_complex()

    out_small = backend.extract_central_slices_rfft_3d_multichannel(
        rfft, rot, output_shape=(8, 8)
    )
    assert out_small.shape == (3, 2, 8, 8 // 2 + 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shifts_default_to_xyz_order(backend):
    """Shifts are xyz / xy by default; the zyx / yx flags take them flipped."""
    torch.manual_seed(0)
    d, P = 16, 4
    rfft = torch.randn(d, d, d // 2 + 1, dtype=torch.complex64)
    proj = torch.randn(P, d, d // 2 + 1, dtype=torch.complex64)
    rot = _rand_rot(P, 3)
    s3 = torch.randn(1, P, 3) * 0.5
    s2 = torch.randn(1, P, 2) * 0.5
    flipped = {
        "shifts_3d": s3.flip(-1),
        "shifts_2d": s2.flip(-1),
        "zyx_shifts": True,
        "yx_shifts": True,
    }

    xyz = backend.extract_central_slices_rfft_3d(rfft, rot, shifts_3d=s3, shifts_2d=s2)
    zyx = backend.extract_central_slices_rfft_3d(rfft, rot, **flipped)
    unshifted = backend.extract_central_slices_rfft_3d(rfft, rot)
    assert torch.equal(xyz, zyx)
    assert not torch.allclose(xyz, unshifted, atol=1e-4)

    xyz_vol, _ = backend.insert_central_slices_rfft_3d(
        proj, (d,) * 3, rot, shifts_3d=s3, shifts_2d=s2
    )
    zyx_vol, _ = backend.insert_central_slices_rfft_3d(proj, (d,) * 3, rot, **flipped)
    # atomic accumulation order varies between runs: not bit-for-bit
    assert torch.allclose(xyz_vol, zyx_vol, rtol=1e-5, atol=1e-5)
