"""Extraction and insertion of central lines, 3D and 2D, on both backends.

A central line is the degenerate central slice whose in-plane axis has
collapsed to its DC row, posed by a direction. The lines are checked against
the central slices on the shared geometry, against the analytic projection of a
disk, and by a density-compensated insertion that recovers the volume or image.
"""

import numpy as np
import pytest
import torch
from _fourier_cases import (
    LINE_KINDS,
    N_POSES,
    SIDELENGTH,
    hermitian_lines,
    line_function,
    random_directions,
    random_directions_3d,
    random_rotations,
)
from _ops import BACKENDS


def _rfft(volume: torch.Tensor) -> torch.Tensor:
    """rfft with DC at origin (this package's layout), fftshifted real input."""
    v = torch.fft.fftshift(volume, dim=(-3, -2, -1))
    return torch.fft.rfftn(v, dim=(-3, -2, -1)).contiguous()


def _img_rfft(image: torch.Tensor) -> torch.Tensor:
    return torch.fft.rfftn(
        torch.fft.fftshift(image, dim=(-2, -1)), dim=(-2, -1)
    ).contiguous()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_line_equals_slice_dc_row(backend, interp):
    """A line at ``u = R @ x_hat`` equals the y=0 (DC) row of the R-slice, exactly."""
    torch.manual_seed(0)
    d = 32
    rfft = _rfft(torch.randn(d, d, d, dtype=torch.float32))
    rot = random_rotations(6, 2)
    u = rot[:, :, 2].contiguous()  # third column = the slice's x-axis direction
    cut = 0.25
    sl = backend.extract_central_slices_rfft_3d(
        rfft,
        zyx_matrices=True,
        rotation_matrices=rot,
        fftfreq_max=cut,
        interpolation=interp,
    )  # (6, d, d//2+1)
    ln = backend.extract_central_lines_rfft_3d(
        rfft, directions=u, fftfreq_max=cut, interpolation=interp, zyx_directions=True
    )  # (6, d//2+1)
    assert ln.shape == (6, d // 2 + 1)
    assert torch.equal(ln, sl[:, 0, :])


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_shifts_3d_equals_slice_dc_row(backend):
    """The line's 3D (u.t) shift phase matches the slice kernel on the DC row."""
    torch.manual_seed(0)
    d = 32
    rfft = _rfft(torch.randn(d, d, d, dtype=torch.float32))
    rot = random_rotations(5, 2)
    u = rot[:, :, 2].contiguous()
    s3 = torch.randn(1, 5, 3) * 0.4
    cut = 0.25
    sl = backend.extract_central_slices_rfft_3d(
        rfft,
        zyx_matrices=True,
        rotation_matrices=rot,
        shifts_3d=s3,
        fftfreq_max=cut,
        zyx_shifts=True,
    )
    ln = backend.extract_central_lines_rfft_3d(
        rfft,
        directions=u,
        shifts_3d=s3,
        fftfreq_max=cut,
        zyx_directions=True,
        zyx_shifts=True,
    )
    # separately compiled phase code: equal to float32 rounding, not bit-for-bit
    assert torch.allclose(ln, sl[:, 0, :], rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_roundtrip_reconstruction(backend):
    """Lines covering the sphere, inserted + density-compensated, recover the volume."""
    torch.manual_seed(0)
    d = 32
    grid = torch.stack(
        torch.meshgrid(*[torch.arange(d) - d / 2] * 3, indexing="ij"), 0
    ).float()
    vol = torch.zeros(d, d, d)
    for c in [(-6, 2, 4), (5, -3, -2), (0, 7, -5)]:
        r2 = sum((grid[i] - c[i]) ** 2 for i in range(3))
        vol += torch.exp(-r2 / 8.0)
    rfft = _rfft(vol)

    u = random_directions_3d(4000, 7)
    lines = backend.extract_central_lines_rfft_3d(
        rfft, directions=u, zyx_directions=True
    )
    weights = torch.ones_like(lines.real)
    data_vol, wvol = backend.insert_central_lines_rfft_3d(
        lines, (d,) * 3, directions=u, weights=weights, zyx_directions=True
    )
    recon = data_vol / wvol.clamp(min=1.0)

    kz = torch.fft.fftfreq(d)[:, None, None] * d
    ky = torch.fft.fftfreq(d)[None, :, None] * d
    kx = torch.fft.rfftfreq(d)[None, None, :] * d
    kr = (kz**2 + ky**2 + kx**2).sqrt()
    covered = wvol > 0.5

    def corr(a, b, m):
        a, b = a[m], b[m]
        num = torch.real(torch.sum(torch.conj(a) * b))
        return (
            num / (a.abs().pow(2).sum().sqrt() * b.abs().pow(2).sum().sqrt())
        ).item()

    for lo, hi in [(2, 5), (5, 8), (8, 11)]:
        m = covered & (kr >= lo) & (kr < hi)
        assert corr(rfft, recon, m) > 0.85

    real_recon = torch.fft.ifftshift(
        torch.fft.irfftn(recon, s=(d, d, d), dim=(-3, -2, -1)), dim=(-3, -2, -1)
    )
    c = torch.corrcoef(torch.stack([vol.flatten(), real_recon.flatten()]))[0, 1]
    assert c > 0.9


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_rank_single_and_multichannel(backend):
    """Fourier-layer extract/insert: single (squeeze) vs multichannel (transpose)."""
    torch.manual_seed(0)
    d, P, bv = 24, 5, 3
    dh = d // 2 + 1
    u = random_directions_3d(P, 1)
    vols = torch.randn(bv, d, d, dh, dtype=torch.complex64)

    s0 = backend.extract_central_lines_rfft_3d(vols[0], u, zyx_directions=True)
    assert s0.shape == (P, dh)

    sm = backend.extract_central_lines_rfft_3d_multichannel(
        vols, u, zyx_directions=True
    )
    assert sm.shape == (P, bv, dh)
    for i in range(bv):
        assert torch.allclose(
            sm[:, i],
            backend.extract_central_lines_rfft_3d(vols[i], u, zyx_directions=True),
        )

    dirs_pv = torch.stack([random_directions_3d(P, i + 1) for i in range(bv)])
    smp = backend.extract_central_lines_rfft_3d_multichannel(
        vols, dirs_pv, zyx_directions=True
    )
    assert smp.shape == (P, bv, dh)
    for i in range(bv):
        assert torch.allclose(
            smp[:, i],
            backend.extract_central_lines_rfft_3d(
                vols[i], dirs_pv[i], zyx_directions=True
            ),
        )

    lines = torch.randn(P, dh, dtype=torch.complex64)
    v0, w0 = backend.insert_central_lines_rfft_3d(
        lines, (d,) * 3, u, zyx_directions=True
    )
    assert v0.shape == w0.shape == (d, d, dh)

    lines_m = torch.randn(P, bv, dh, dtype=torch.complex64)
    vm, wm = backend.insert_central_lines_rfft_3d_multichannel(
        lines_m, (d,) * 3, u, zyx_directions=True
    )
    assert vm.shape == wm.shape == (bv, d, d, dh)
    for i in range(bv):
        vi, _ = backend.insert_central_lines_rfft_3d(
            lines_m[:, i], (d,) * 3, u, zyx_directions=True
        )
        assert torch.allclose(vm[i], vi)

    # gradients flow through the rank adaptation (squeeze / transpose)
    v = vols[0].clone().requires_grad_(True)
    backend.extract_central_lines_rfft_3d(v, u, zyx_directions=True).abs().pow(
        2
    ).sum().backward()
    assert v.grad is not None and v.grad.shape == vols[0].shape


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_output_length(backend):
    """A shorter output_length yields a shorter half-line matching the slice row."""
    torch.manual_seed(0)
    d = 32
    rfft = _rfft(torch.randn(d, d, d, dtype=torch.float32))
    rot = random_rotations(4, 1)
    u = rot[:, :, 2].contiguous()
    L = 20
    ln = backend.extract_central_lines_rfft_3d(
        rfft, directions=u, output_length=L, zyx_directions=True
    )
    assert ln.shape == (4, L // 2 + 1)
    sl = backend.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot, output_shape=(L, L)
    )
    assert torch.equal(ln, sl[:, 0, :])


@pytest.mark.parametrize("backend", BACKENDS)
def test_directions_and_shifts_default_to_xyz_order(backend):
    """Directions / shifts are xyz by default; the zyx flags take them flipped."""
    torch.manual_seed(0)
    d, P = 16, 5
    rfft = _rfft(torch.randn(d, d, d, dtype=torch.float32))
    lines = hermitian_lines(P, d, 7)
    u = random_directions_3d(P, 1)
    s3 = torch.randn(1, P, 3) * 0.5
    flipped = {
        "directions": u.flip(-1),
        "shifts_3d": s3.flip(-1),
        "zyx_directions": True,
        "zyx_shifts": True,
    }

    xyz = backend.extract_central_lines_rfft_3d(rfft, u, shifts_3d=s3)
    zyx = backend.extract_central_lines_rfft_3d(rfft, **flipped)
    assert torch.equal(xyz, zyx)

    xyz_vol, _ = backend.insert_central_lines_rfft_3d(lines, (d,) * 3, u, shifts_3d=s3)
    zyx_vol, _ = backend.insert_central_lines_rfft_3d(lines, (d,) * 3, **flipped)
    # atomic accumulation order varies between runs: not bit-for-bit
    assert torch.allclose(xyz_vol, zyx_vol, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_xyz_direction_matches_xyz_rotation_matrix(backend):
    """The line along an xyz matrix's x-axis column is that slice's DC row."""
    torch.manual_seed(0)
    d = 32
    rfft = _rfft(torch.randn(d, d, d, dtype=torch.float32))
    rot_xyz = random_rotations(6, 2)
    sl = backend.extract_central_slices_rfft_3d(rfft, rotation_matrices=rot_xyz)
    ln = backend.extract_central_lines_rfft_3d(
        rfft, directions=rot_xyz[:, :, 0].contiguous()
    )
    assert torch.equal(ln, sl[:, 0, :])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_2d_crop_line_matches_3d_volume_line(backend, interp):
    """A 2D line through a crop's FT equals the 3D line at u3d = R @ (0, uy, ux)."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 40
    g = torch.stack(
        torch.meshgrid(*[torch.arange(d) - d / 2] * 3, indexing="ij"), 0
    ).float()
    vol = sum(
        torch.exp(-((g[0] - a) ** 2 + (g[1] - b) ** 2 + (g[2] - c) ** 2) / 9.0)
        for a, b, c in [(-5, 3, 4), (4, -3, -2), (0, 5, -4)]
    )
    vr = torch.fft.rfftn(
        torch.fft.fftshift(vol, dim=(-3, -2, -1)), dim=(-3, -2, -1)
    ).contiguous()
    R = torch.tensor(
        Rotation.random(1, random_state=3).as_matrix(), dtype=torch.float32
    )
    crop = backend.extract_central_slices_rfft_3d(
        vr, zyx_matrices=True, rotation_matrices=R
    )[0]  # 2D rfft crop
    cut = 0.25
    for uy, ux in [(1.0, 0.0), (0.0, 1.0), (0.6, 0.8), (-0.7, 0.7)]:
        u2 = torch.tensor([uy, ux])
        u2 = u2 / u2.norm()
        l2 = backend.extract_central_lines_rfft_2d(
            crop, u2, fftfreq_max=cut, interpolation=interp, yx_directions=True
        ).reshape(-1)
        u3 = R[0] @ torch.tensor([0.0, u2[0], u2[1]])
        l3 = backend.extract_central_lines_rfft_3d(
            vr,
            directions=u3,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_directions=True,
        ).reshape(-1)
        m = torch.arange(len(l2)) <= cut * d
        rel = (l2[m] - l3[m]).abs().sum() / (l3[m].abs().sum() + 1e-9)
        assert rel < 0.05  # interp-of-interp vs direct


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_disk_projection_slice(backend):
    """irfft of a disk's 2D line == the analytic chord profile, for any direction."""
    N, r = 128, 20.0
    yy, xx = torch.meshgrid(
        torch.arange(N) - N / 2, torch.arange(N) - N / 2, indexing="ij"
    )
    disk = ((yy**2 + xx**2).sqrt() < r).float()
    dr = _img_rfft(disk)
    t = torch.arange(N) - N / 2
    chord = 2 * torch.sqrt(torch.clamp(r**2 - t**2, min=0))
    for uy, ux in [(1.0, 0.0), (0.0, 1.0), (0.707, 0.707)]:
        u = torch.tensor([uy, ux])
        u = u / u.norm()
        line = backend.extract_central_lines_rfft_2d(dr, u, yx_directions=True).reshape(
            -1
        )
        prof = torch.fft.fftshift(torch.fft.irfft(line, n=N))
        c = torch.corrcoef(torch.stack([prof, chord]))[0, 1]
        assert c > 0.99


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_roundtrip_reconstruction(backend):
    """Lines over 180 directions, inserted + density-compensated, recover the image."""
    N = 48
    yy, xx = torch.meshgrid(
        torch.arange(N) - N / 2, torch.arange(N) - N / 2, indexing="ij"
    )
    ph = ((yy**2 + xx**2).sqrt() < 10).float()
    ph += 0.5 * ((torch.abs(yy - 8) < 3) & (torch.abs(xx + 6) < 9)).float()
    pr = _img_rfft(ph)
    th = torch.linspace(0, np.pi, 180)[:-1]
    U = torch.stack([torch.sin(th), torch.cos(th)], -1)
    lines = backend.extract_central_lines_rfft_2d(pr, U, yx_directions=True)
    # unit weights by default: the weight image is the sampling density
    img, wimg = backend.insert_central_lines_rfft_2d(
        lines, (N, N), U, yx_directions=True
    )
    recon = torch.fft.ifftshift(
        torch.fft.irfftn(img / wimg.clamp(min=1.0), s=(N, N), dim=(-2, -1)),
        dim=(-2, -1),
    )
    c = torch.corrcoef(torch.stack([ph.flatten(), recon.flatten()]))[0, 1]
    assert c > 0.95


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_rank_single_and_multichannel(backend):
    torch.manual_seed(0)
    H, P, bv = 32, 5, 3
    Hh = H // 2 + 1
    u = random_directions(P, 2, 1)
    imgs = torch.randn(bv, H, Hh, dtype=torch.complex64)

    s0 = backend.extract_central_lines_rfft_2d(imgs[0], u, yx_directions=True)
    assert s0.shape == (P, Hh)

    sm = backend.extract_central_lines_rfft_2d_multichannel(imgs, u, yx_directions=True)
    assert sm.shape == (P, bv, Hh)
    for i in range(bv):
        assert torch.allclose(
            sm[:, i],
            backend.extract_central_lines_rfft_2d(imgs[i], u, yx_directions=True),
        )

    lines = torch.randn(P, Hh, dtype=torch.complex64)
    v0, w0 = backend.insert_central_lines_rfft_2d(
        lines, (H,) * 2, u, yx_directions=True
    )
    assert v0.shape == w0.shape == (H, Hh)

    lines_m = torch.randn(P, bv, Hh, dtype=torch.complex64)
    vm, wm = backend.insert_central_lines_rfft_2d_multichannel(
        lines_m, (H,) * 2, u, yx_directions=True
    )
    assert vm.shape == wm.shape == (bv, H, Hh)

    v = imgs[0].clone().requires_grad_(True)
    backend.extract_central_lines_rfft_2d(v, u, yx_directions=True).abs().pow(
        2
    ).sum().backward()
    assert v.grad is not None and v.grad.shape == imgs[0].shape


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_shift_phase_ramp(backend):
    """A 2D shift t applies exp(-2pi/N * s*(u.t)) to the line."""
    torch.manual_seed(0)
    H = 48
    cut = 0.25
    img = torch.randn(H, H // 2 + 1, dtype=torch.complex64)
    u = random_directions(4, 2, 1)
    t = torch.randn(4, 2)
    l0 = backend.extract_central_lines_rfft_2d(
        img, u, fftfreq_max=cut, yx_directions=True
    )
    ls = backend.extract_central_lines_rfft_2d(
        img, u, shifts_2d=t, fftfreq_max=cut, yx_directions=True, yx_shifts=True
    )
    s = torch.arange(H // 2 + 1).float()
    udott = (u * t).sum(-1)
    phase = -2 * np.pi / H * s[None, :] * udott[:, None]
    ramp = torch.complex(torch.cos(phase), torch.sin(phase))
    m = s <= cut * H
    assert torch.allclose(ls[:, m], (l0 * ramp)[:, m], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_directions_and_shifts_default_to_xy_order(backend):
    """Directions / shifts are xy by default; the yx flags take them flipped."""
    torch.manual_seed(0)
    H, P = 32, 5
    img = torch.randn(H, H // 2 + 1, dtype=torch.complex64)
    lines = hermitian_lines(P, H, 7)
    u = random_directions(P, 2, 1)
    t = torch.randn(P, 2) * 0.5
    flipped = {
        "directions": u.flip(-1),
        "shifts_2d": t.flip(-1),
        "yx_directions": True,
        "yx_shifts": True,
    }

    xy = backend.extract_central_lines_rfft_2d(img, u, shifts_2d=t)
    yx = backend.extract_central_lines_rfft_2d(img, **flipped)
    assert torch.equal(xy, yx)
    assert not torch.allclose(
        xy, backend.extract_central_lines_rfft_2d(img, u), atol=1e-4
    )

    xy_img, _ = backend.insert_central_lines_rfft_2d(lines, (H,) * 2, u, shifts_2d=t)
    yx_img, _ = backend.insert_central_lines_rfft_2d(lines, (H,) * 2, **flipped)
    # atomic accumulation order varies between runs: not bit-for-bit
    assert torch.allclose(xy_img, yx_img, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("line_length", [SIDELENGTH, SIDELENGTH - 1])
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_lines_have_no_corners(backend, kind, line_length):
    """A line's frequencies stop at its Nyquist, so ``fftfreq_max=None`` and the
    default 0.5 give the same lines, even and odd."""
    ndim = LINE_KINDS[kind]["ndim"]
    args = (LINE_KINDS[kind]["array"](), random_directions(N_POSES, ndim, seed=4))
    extract = line_function(backend, "extract", kind)
    default = extract(*args, output_length=line_length)
    assert torch.equal(
        default, extract(*args, output_length=line_length, fftfreq_max=None)
    )
