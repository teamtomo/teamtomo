"""Equivalences between the geometry parameters of TiltSeries.

These tests document which parameters express the same degrees of freedom
(the gauge freedoms in the TiltSeries docstring). "Same geometry" means: every
tomogram-space point lands on the same detector position in every tilt AND has the same
microscope-space height (which sets its defocus), so projection and CTF agree.
"""

import torch
from torch_affine_utils.transforms_3d import Rx, Ry, Rz, T

from torch_cryo_image_models import TiltSeries

torch.manual_seed(0)
N_TILTS = 9
TILTS = torch.linspace(-48.0, 48.0, N_TILTS)
AXIS = 85.0 + torch.randn(N_TILTS)
SHIFTS = 30.0 * torch.randn(N_TILTS, 2)
POINTS = 2000.0 * (torch.rand(50, 3) - 0.5)  # zyx, Angstroms


def _ts(**kwargs) -> TiltSeries:
    base = {
        "tilt_angles": TILTS,
        "tilt_axis_angle": AXIS,
        "sample_translations": SHIFTS,
    }
    base.update(kwargs)
    return TiltSeries(**base)


def _yx_and_height(ts: TiltSeries) -> tuple[torch.Tensor, torch.Tensor]:
    """Detector yx (n_points, n_tilts, 2) and microscope-space height z."""
    zyxw = ts.project_points(POINTS, output_zyxw=True)
    return zyxw[..., 1:3], zyxw[..., 0]


def _assert_same(a: TiltSeries, b: TiltSeries, height: bool = True) -> None:
    yx_a, z_a = _yx_and_height(a)
    yx_b, z_b = _yx_and_height(b)
    torch.testing.assert_close(yx_a, yx_b, atol=2e-2, rtol=0)
    if height:
        torch.testing.assert_close(z_a, z_b, atol=2e-2, rtol=0)


def _zyx_euler(r: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Decompose rotations r (..., 3, 3) as Rz(a) @ Ry(b) @ Rx(c) (zyx matrices)."""
    b = -torch.rad2deg(torch.asin(r[..., 0, 2].clamp(-1, 1)))
    c = torch.rad2deg(torch.atan2(r[..., 0, 1], r[..., 0, 0]))
    a = torch.rad2deg(torch.atan2(r[..., 1, 2], r[..., 2, 2]))
    return a, b, c


def test_constant_x_tilt_is_a_rotation_in_stage2tomo():
    """Constant x_tilts == Rx in tomo2stage (stage2tomo = Rx(-c))."""
    c = 9.4
    a = _ts(x_tilts=c)
    b = _ts(stage2tomo=Rx(-c))
    _assert_same(a, b)


def test_tilt_angle_offset_is_a_rotation_in_stage2tomo():
    """A constant offset on every tilt angle == Ry in tomo2stage."""
    delta, c = -0.83, 9.41
    a = _ts(tilt_angles=TILTS + delta, x_tilts=c)
    # the same specimen plane as one per-series rotation
    b = _ts(stage2tomo=torch.linalg.inv(Ry(delta) @ Rx(c)))
    _assert_same(a, b)


def test_mean_of_per_view_x_tilts_moves_exactly_into_stage2tomo():
    """Rx(c_i) = Rx(c_i - m) Rx(m): the constant part of x_tilts is per series."""
    x = 2.0 + 0.3 * torch.randn(N_TILTS)
    m = x.mean()
    a = _ts(x_tilts=x)
    b = _ts(x_tilts=x - m, stage2tomo=Rx(-m))
    _assert_same(a, b)


def test_a_stage_space_rotation_composed_onto_tomo2stage_is_a_common_rotation():
    """tomo2stage -> G @ tomo2stage == R_i -> R_i @ G: a frame fit (e.g. the CTF
    fit of the specimen plane) composing onto tomo2stage is the common part of
    the per-tilt angles."""
    g = Ry(-0.83) @ Rx(9.41)
    tomo2stage = Rz(17.0) @ Ry(-4.0) @ Rx(6.0)
    a = _ts(stage2tomo=torch.linalg.inv(g @ tomo2stage))
    b = _ts(tilt_angles=TILTS - 0.83, x_tilts=9.41)
    b.tomo2stage = tomo2stage
    _assert_same(a, b)


def test_per_series_translation_is_per_tilt_shifts_plus_defocus():
    """A translation in stage2tomo == per-tilt 2D shifts + a per-tilt height.

    The height offset per tilt is what a per-tilt defocus absorbs, so with free
    per-tilt shifts and defocus a per-series translation is not a separate
    degree of freedom.
    """
    t = torch.tensor([150.0, -80.0, 40.0])  # zyx, Angstroms
    rot = Ry(2.0) @ Rx(-7.0)
    a = _ts(stage2tomo=rot @ T(t))
    # tomo -> stage is T(-t) @ rot^-1: points move by -t in stage space,
    # i.e. by -R_i t in microscope space.
    b0 = _ts(stage2tomo=rot)
    moved = -(b0.stage2scope[:, :3, :3] @ t)  # (n_tilts, 3) zyx, scope space
    rz = Rz(AXIS)[:, :3, :3]
    moved_det = (rz @ moved[..., None])[..., 0]  # in-plane rotation, keeps z
    b = _ts(stage2tomo=rot, sample_translations=SHIFTS + moved_det[:, 1:])
    # image_shifts is the same for both: it is the combined detector shift
    torch.testing.assert_close(a.image_shifts, b.image_shifts, atol=2e-2, rtol=0)
    yx_a, z_a = _yx_and_height(a)
    yx_b, z_b = _yx_and_height(b)
    torch.testing.assert_close(yx_a, yx_b, atol=2e-2, rtol=0)
    # heights differ by a per-tilt constant: absorbed by defocus[t]
    torch.testing.assert_close(z_a, z_b + moved[:, 0], atol=2e-2, rtol=0)


def test_any_per_series_rotation_folds_into_per_tilt_euler_angles():
    """R_i @ S re-decomposes into (axis_i', tilt_i', x_tilt_i'): RELION export.

    RELION has no per-series frame (rlnTomoXTilt/YTilt/ZRot per tilt), so a
    non-identity stage2tomo can only be written there if per-tilt x-tilt
    exists. Exact while |tilt'| < 90 degrees.
    """
    a = _ts(stage2tomo=Rz(5.0) @ Ry(-1.5) @ Rx(9.4))
    r = a.stage2scope @ a.tomo2stage  # per tilt, (n_tilts, 4, 4)
    r_full = Rz(AXIS) @ r  # include the in-plane rotation
    axis, tilt, xtilt = _zyx_euler(r_full[:, :3, :3])
    b = _ts(tilt_axis_angle=axis, tilt_angles=tilt, x_tilts=xtilt)
    _assert_same(a, b)


def test_z_flip_is_negated_angles_for_projection_but_not_for_height():
    """F R(tilt, x) F = R(-tilt, -x): same image, opposite height (the hand).

    Only the heights, i.e. the defocus, tell a z flip in stage2tomo apart from
    negated angles.
    """
    f = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0]))
    a = _ts(x_tilts=3.0, stage2tomo=f)
    b = _ts(tilt_angles=-TILTS, x_tilts=-3.0)
    yx_a, z_a = _yx_and_height(a)
    yx_b, z_b = _yx_and_height(b)
    torch.testing.assert_close(yx_a, yx_b, atol=2e-2, rtol=0)
    torch.testing.assert_close(z_a, -z_b, atol=2e-2, rtol=0)


def test_ctf_plane_in_stage2tomo_is_the_tomogram_z0_plane():
    """A CTF-fitted plane (delta, x_tilt) in tomo2stage: specimen = tomogram z = 0.

    Heights of tomogram points on z = 0 equal those of a plane fitted with
    the angles in each tilt, h = -(n_y y + n_x x) / n_z with
    n = R_i[:, :3, 0] of R_i = Ry(tilt + delta) @ Rx(x_tilt).
    """
    delta, c = -0.83, 9.41
    ts = _ts(stage2tomo=torch.linalg.inv(Ry(delta) @ Rx(c)))
    # points on the specimen plane: z = 0 in tomogram space
    yx = 2000.0 * (torch.rand(40, 2) - 0.5)
    plane_points = torch.cat([torch.zeros(40, 1), yx], dim=-1)
    zyxw = ts.project_points(plane_points, output_zyxw=True)  # (40, n_tilts, 4)
    z = zyxw[..., 0]
    # per-tilt angles: lift the scope-space (y, x) of each point onto the plane
    proto = (Ry(TILTS + delta) @ Rx(c))[:, :3, :3]  # (n_tilts, 3, 3)
    n = proto[:, :, 0]  # plane normal (stage z axis) in scope space, zyx
    scope_yx = torch.einsum("tij,pj->pti", proto, plane_points)[..., 1:]
    h = -(n[:, 1] * scope_yx[..., 0] + n[:, 2] * scope_yx[..., 1]) / n[:, 0]
    torch.testing.assert_close(z, h, atol=2e-2, rtol=0)
