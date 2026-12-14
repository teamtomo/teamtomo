import pytest
import torch
from torch_ctf import calculate_ctf_2d

from torch_tilt_series import (
    TiltSeries,
    calculate_ctf_at_points,
    calculate_defocus_at_points,
    from_warp_xml,
)

ANGLES = torch.tensor([-30.0, 0.0, 30.0])

CTF = {
    "defocus": torch.tensor([3.0, 3.2, 3.4]),
    "astigmatism": torch.tensor([0.05, -0.03, 0.0]),
    "astigmatism_angle": torch.tensor([20.0, 60.0, -45.0]),
    "phase_shift": torch.tensor([0.0, 30.0, 90.0]),
    "voltage": 300.0,
    "spherical_aberration": 2.7,
    "amplitude_contrast": 0.07,
}


def _tilt_series(**kwargs):
    return TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor([85.0, 85.0, 85.0]),
        sample_translations=torch.zeros(3, 2),
        **kwargs,
    )


def _with_ctf(**overrides):
    return _tilt_series(**{**CTF, **overrides})


def test_scope_z_is_z_after_sample2scope():
    ts = _tilt_series()
    points = torch.tensor([[100.0, -200.0, 300.0], [0.0, 0.0, 1000.0]])
    expected = (ts.sample2scope[:, :3, :3] @ points.T)[:, 0, :].T
    assert torch.allclose(ts.scope_z(points), expected, atol=1e-3)
    # at zero tilt the height of a point is its sample z
    assert torch.allclose(ts.scope_z(points)[:, 1], points[:, 0])


def test_defocus_at_points_reference_plane_and_gradient_sign():
    ts = _with_ctf()
    centre = torch.zeros(1, 3)
    assert torch.allclose(calculate_defocus_at_points(ts, centre)[0], ts.defocus)
    # +z (towards the source) is less underfocus; at zero tilt by exactly z
    above = torch.tensor([[500.0, 0.0, 0.0]])  # 500 A = 0.05 um
    defocus = calculate_defocus_at_points(ts, above)[0]
    assert torch.isclose(defocus[1], ts.defocus[1] - 0.05)
    # a point off the tilt axis: same defocus at zero tilt, different when tilted
    off_axis = torch.tensor([[0.0, 0.0, 1000.0]])
    d = calculate_defocus_at_points(ts, off_axis)[0]
    assert torch.isclose(d[1], ts.defocus[1])
    assert not torch.isclose(d[0], ts.defocus[0])


def test_ctf_at_points_matches_torch_ctf():
    ts = _with_ctf()
    points = torch.tensor([[200.0, 100.0, -300.0], [-400.0, 50.0, 800.0]])
    ctf = calculate_ctf_at_points(ts, points, image_shape=(32, 40), pixel_spacing=4.0)
    assert ctf.shape == (2, 3, 32, 21)
    defocus = calculate_defocus_at_points(ts, points)
    for p in range(2):
        for t in range(3):
            expected = calculate_ctf_2d(
                defocus=defocus[p, t],
                astigmatism=ts.astigmatism[t],
                astigmatism_angle=ts.astigmatism_angle[t],
                voltage=300.0,
                spherical_aberration=2.7,
                amplitude_contrast=0.07,
                phase_shift=ts.phase_shift[t],
                pixel_size=4.0,
                image_shape=(32, 40),
                rfft=True,
                fftshift=False,
            )
            assert torch.allclose(ctf[p, t], expected, atol=1e-5)
    # torch-ctf sign: -amplitude_contrast at zero frequency without phase shift
    assert torch.isclose(ctf[0, 0, 0, 0], torch.tensor(-0.07), atol=1e-6)
    full = calculate_ctf_at_points(ts, points, (32, 40), 4.0, rfft=False)
    assert full.shape == (2, 3, 32, 40)


def test_unset_astigmatism_and_phase_are_zero():
    point = torch.tensor([[100.0, 200.0, 300.0]])
    explicit = _with_ctf(
        astigmatism=torch.zeros(3), astigmatism_angle=0.0, phase_shift=0.0
    )
    implicit = _with_ctf(astigmatism=None, astigmatism_angle=None, phase_shift=None)
    assert torch.allclose(
        calculate_ctf_at_points(explicit, point, (16, 16), 3.0),
        calculate_ctf_at_points(implicit, point, (16, 16), 3.0),
    )


def test_negative_astigmatism_is_positive_at_angle_plus_90():
    a = _with_ctf(astigmatism=-0.04, astigmatism_angle=10.0)
    b = _with_ctf(astigmatism=0.04, astigmatism_angle=100.0)
    point = torch.tensor([[100.0, 200.0, 300.0]])
    ctf_a = calculate_ctf_at_points(a, point, (48, 48), 3.0)
    ctf_b = calculate_ctf_at_points(b, point, (48, 48), 3.0)
    assert torch.allclose(ctf_a, ctf_b, atol=1e-4)


def test_ctf_at_points_gradients_are_finite():
    ts = _with_ctf(astigmatism=torch.zeros(3))  # zero: sqrt would give NaN
    for name in CTF:
        getattr(ts, name).requires_grad_(True)
    points = torch.tensor([[100.0, 0.0, 500.0]], requires_grad=True)
    calculate_ctf_at_points(ts, points, (16, 16), 5.0).square().sum().backward()
    assert torch.isfinite(points.grad).all() and points.grad.abs().sum() > 0
    for name in CTF:
        assert torch.isfinite(getattr(ts, name).grad).all(), name


def test_ctf_fields_follow_copy_and_to():
    ts = _with_ctf()
    copied = ts.copy()
    copied.defocus[0] = 0.0
    assert ts.defocus[0] == 3.0
    assert copied.voltage == ts.voltage
    ts.to("cpu")
    assert ts.defocus.device.type == "cpu"
    assert _tilt_series().copy().defocus is None


def test_missing_ctf_raises():
    with pytest.raises(ValueError, match="defocus"):
        calculate_defocus_at_points(_tilt_series(), torch.zeros(1, 3))
    with pytest.raises(ValueError, match="voltage"):
        calculate_ctf_at_points(_with_ctf(voltage=None), torch.zeros(1, 3), (8, 8), 1.0)


def _warp_ctf_xml(
    inverted="False",
    use_tilt=("True", "True", "True"),
    grids=True,
    level_x="0",
    level_y="0",
):
    def lines(values):
        return "\n".join(str(v) for v in values)

    def grid(name, values):
        nodes = "".join(
            f'<Node X="0" Y="0" Z="{z}" Value="{v}" />' for z, v in enumerate(values)
        )
        return f'<{name} Width="1" Height="1" Depth="3">{nodes}</{name}>\n'

    ctf_grids = (
        grid("GridCTF", [3.0, 3.5, 4.0])
        + grid("GridCTFDefocusDelta", [0.2, -0.1, 0.0])
        + grid("GridCTFDefocusAngle", [10.0, 20.0, 30.0])
        + grid("GridCTFPhase", [0.0, 0.25, 0.5])
        if grids
        else ""
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<TiltSeries AreAnglesInverted="{inverted}" '
        f'LevelAngleX="{level_x}" LevelAngleY="{level_y}">\n'
        f"<Angles>{lines([-30.0, 0.0, 30.0])}</Angles>\n"
        f"<UseTilt>{lines(use_tilt)}</UseTilt>\n"
        f"<AxisAngle>{lines([85.0] * 3)}</AxisAngle>\n"
        f"<AxisOffsetX>{lines([0.0] * 3)}</AxisOffsetX>\n"
        f"<AxisOffsetY>{lines([0.0] * 3)}</AxisOffsetY>\n"
        "<CTF>"
        '<Param Name="PixelSize" Value="1.5" />'
        '<Param Name="Voltage" Value="200.0" />'
        '<Param Name="Cs" Value="2.1" />'
        '<Param Name="Amplitude" Value="0.1" />'
        '<Param Name="Defocus" Value="2.5" />'
        '<Param Name="DefocusDelta" Value="0.4" />'
        '<Param Name="DefocusAngle" Value="70" />'
        '<Param Name="PhaseShift" Value="0.5" />'
        "</CTF>\n" + ctf_grids + "</TiltSeries>"
    )


def test_from_warp_xml_loads_ctf_grids(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(_warp_ctf_xml())
    ts = from_warp_xml(path)
    assert torch.allclose(ts.defocus, torch.tensor([3.0, 3.5, 4.0]))
    # Warp's full DefocusDelta -> half of it
    assert torch.allclose(ts.astigmatism, torch.tensor([0.1, -0.05, 0.0]))
    assert torch.allclose(ts.astigmatism_angle, torch.tensor([10.0, 20.0, 30.0]))
    assert torch.allclose(ts.phase_shift, torch.tensor([0.0, 45.0, 90.0]))  # pi->deg
    assert ts.voltage == 200.0
    assert torch.isclose(ts.spherical_aberration, torch.tensor(2.1))
    assert torch.isclose(ts.amplitude_contrast, torch.tensor(0.1))


def test_from_warp_xml_ctf_excluded_tilts_and_global_values(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(_warp_ctf_xml(use_tilt=("True", "False", "True")))
    # the grid runs over every tilt in the file; excluded tilts are dropped after
    assert torch.allclose(from_warp_xml(path).defocus, torch.tensor([3.0, 4.0]))

    path.write_text(_warp_ctf_xml(grids=False))
    ts = from_warp_xml(path)
    assert torch.allclose(ts.defocus, torch.full((3,), 2.5))
    assert torch.allclose(ts.astigmatism, torch.full((3,), 0.2))
    assert torch.allclose(ts.astigmatism_angle, torch.full((3,), 70.0))
    assert torch.allclose(ts.phase_shift, torch.full((3,), 90.0))


def test_from_warp_xml_absorbs_inverted_angles_into_geometry(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(_warp_ctf_xml(level_x="3", level_y="-2"))
    normal = from_warp_xml(path)
    path.write_text(_warp_ctf_xml(inverted="True", level_x="3", level_y="-2"))
    with pytest.warns(UserWarning, match="AreAnglesInverted"):
        inverted = from_warp_xml(path)
    assert torch.allclose(inverted.tilt_angles, -normal.tilt_angles)
    points = torch.tensor([[300.0, -800.0, 1200.0], [-500.0, 400.0, -900.0]])
    # same image positions, opposite height: Warp's inverted defocus gradient
    assert torch.allclose(
        inverted.project_points(points), normal.project_points(points), atol=1e-3
    )
    assert torch.allclose(inverted.scope_z(points), -normal.scope_z(points), atol=1e-3)
    d_normal = calculate_defocus_at_points(normal, points) - normal.defocus
    d_inverted = calculate_defocus_at_points(inverted, points) - inverted.defocus
    assert torch.allclose(d_inverted, -d_normal, atol=1e-6)
