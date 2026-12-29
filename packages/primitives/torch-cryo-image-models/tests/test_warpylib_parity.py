"""Parity of the Warp XML reader and the CTF model with warpylib.

Optional: skipped unless warpylib is installed. warpylib needs its own
environment (it pins an older torch), for example:

    uv venv /path/to/env && uv pip install --python /path/to/env warpylib pytest
    uv pip install --python /path/to/env --no-deps -e packages/primitives/...

then run this file with that environment's python.
"""

import numpy as np
import pytest
import torch

from torch_cryo_image_models import (
    calculate_ctf_at_points,
    calculate_defocus_at_points,
    from_warp_xml,
)

pytest.importorskip("warpxmlfile")
warpylib_tilt_series = pytest.importorskip("warpylib.tilt_series")

N_TILTS = 7
ANGLES = np.linspace(-45.0, 45.0, N_TILTS)
IMAGE_XY = (6000.0, 6000.0)  # Angstrom
VOLUME_XYZ = (6000.0, 6000.0, 3000.0)  # Angstrom
PIXEL_SPACING = 6.0  # of the rendered CTFs


def _xml(inverted: bool, movement: bool = False) -> str:
    def lines(values):
        return "\n".join(str(v) for v in values)

    def grid(name, values):
        nodes = "".join(
            f'<Node X="0" Y="0" Z="{z}" Value="{v}" />' for z, v in enumerate(values)
        )
        return f'<{name} Width="1" Height="1" Depth="{N_TILTS}">{nodes}</{name}>\n'

    def movement_grid(name, scale):  # 3x3 nodes per tilt over the image
        nodes = "".join(
            f'<Node X="{x}" Y="{y}" Z="{z}" '
            f'Value="{scale * np.sin(x + 2 * y + 0.5 * z) + 0.3 * scale}" />'
            for z in range(N_TILTS)
            for y in range(3)
            for x in range(3)
        )
        return f'<{name} Width="3" Height="3" Depth="{N_TILTS}">{nodes}</{name}>\n'

    t = np.arange(N_TILTS)
    movement_grids = (
        movement_grid("GridMovementX", 60.0) + movement_grid("GridMovementY", -40.0)
        if movement
        else ""
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<TiltSeries AreAnglesInverted="{inverted}" '
        f'ImageDimensionsAngstrom="{IMAGE_XY[0]}, {IMAGE_XY[1]}" '
        'LevelAngleX="2" LevelAngleY="-1.5">\n'
        f"<Angles>{lines(ANGLES)}</Angles>\n"
        f"<Dose>{lines(3.0 * t)}</Dose>\n"
        f"<UseTilt>{lines(['True'] * N_TILTS)}</UseTilt>\n"
        f"<AxisAngle>{lines(-84.0 + 0.3 * t)}</AxisAngle>\n"
        f"<AxisOffsetX>{lines(20.0 - 5.0 * t)}</AxisOffsetX>\n"
        f"<AxisOffsetY>{lines(-10.0 + 3.0 * t)}</AxisOffsetY>\n"
        "<CTF>"
        '<Param Name="PixelSize" Value="1.5" />'
        '<Param Name="Voltage" Value="300" />'
        '<Param Name="Cs" Value="2.7" />'
        '<Param Name="Amplitude" Value="0.07" />'
        '<Param Name="Defocus" Value="3.5" />'
        '<Param Name="DefocusDelta" Value="0.1" />'
        '<Param Name="DefocusAngle" Value="30" />'
        '<Param Name="PhaseShift" Value="0" />'
        "</CTF>\n"
        + grid("GridCTF", 3.0 + 0.2 * t)
        + grid("GridCTFDefocusDelta", 0.15 * np.cos(t))  # changes sign
        + grid("GridCTFDefocusAngle", -60.0 + 25.0 * t)
        + grid("GridCTFPhase", 0.05 * t)
        + movement_grids
        + "</TiltSeries>"
    )


def _warpylib(path):
    ts = warpylib_tilt_series.TiltSeries(n_tilts=N_TILTS)
    ts.load_meta(str(path), strict=True)
    ts.volume_dimensions_physical = torch.tensor(VOLUME_XYZ)
    ts.image_dimensions_physical = torch.tensor(IMAGE_XY)
    return ts


def _points_xyz() -> torch.Tensor:
    """Centre, corners and edge midpoints of the bottom, middle and top planes
    of the volume, in warpylib's volume coordinates (xyz, corner origin)."""
    vx, vy, vz = VOLUME_XYZ
    xy = [
        (vx / 2, vy / 2),
        (0, 0),
        (vx, 0),
        (0, vy),
        (vx, vy),
        (vx / 2, 0),
        (0, vy / 2),
    ]
    return torch.tensor(
        [(x, y, z) for z in (0.0, vz / 2, vz) for x, y in xy], dtype=torch.float32
    )


def _centred_zyx(points_xyz: torch.Tensor) -> torch.Tensor:
    return (points_xyz - torch.tensor(VOLUME_XYZ) / 2).flip(-1)


@pytest.mark.parametrize("inverted", [False, True])
def test_defocus_and_projection_match_warpylib(tmp_path, inverted):
    path = tmp_path / "TS_1.xml"
    path.write_text(_xml(inverted))
    points_xyz = _points_xyz()
    reference = _warpylib(path).get_position_in_all_tilts_single(points_xyz)

    if inverted:
        with pytest.warns(UserWarning, match="AreAnglesInverted"):
            ts = from_warp_xml(path, apply_local_shifts=False)
    else:
        ts = from_warp_xml(path, apply_local_shifts=False)
    points = _centred_zyx(points_xyz)

    defocus = calculate_defocus_at_points(ts, points)
    assert torch.allclose(defocus, reference[..., 2], atol=1e-5)
    # warpylib: xy in Angstroms from the image corner; here (y, x) from the centre
    projected_xy = ts.project_points(points).flip(-1) + torch.tensor(IMAGE_XY) / 2
    assert torch.allclose(projected_xy, reference[..., :2], atol=1e-2)


def test_deformation_grids_match_warpylib_inside_the_image(tmp_path):
    """Inside the image the shifted positions match; outside it the grid
    position is clamped here and extrapolated by warpylib, so they differ."""
    path = tmp_path / "TS_1.xml"
    path.write_text(_xml(inverted=False, movement=True))
    g = torch.linspace(0, 1, 9)
    points_xyz = torch.stack(
        torch.meshgrid(g, g, torch.tensor([0.0, 0.5, 1.0]), indexing="ij"), dim=-1
    ).reshape(-1, 3) * torch.tensor(VOLUME_XYZ)
    reference = _warpylib(path).get_position_in_all_tilts_single(points_xyz)

    points = _centred_zyx(points_xyz)
    image_xy = torch.tensor(IMAGE_XY)
    ts = from_warp_xml(path)
    projected_xy = ts.project_points(points).flip(-1) + image_xy / 2
    # the grids are evaluated at the position before the shift
    unshifted = from_warp_xml(path, apply_local_shifts=False)
    unshifted_xy = unshifted.project_points(points).flip(-1) + image_xy / 2
    inside = ((unshifted_xy >= 0) & (unshifted_xy <= image_xy)).all(dim=-1)
    assert inside.any() and (~inside).any()
    assert (projected_xy - unshifted_xy).abs().max() > 10  # the grids do shift

    difference = (projected_xy - reference[..., :2]).norm(dim=-1)
    assert difference[inside].max() < 1e-2
    # outside: bounded by the size of the shifts, not a match
    assert difference[~inside].max() < 2 * 1.3 * 60.0


def test_ctf_matches_warpylib(tmp_path):
    path = tmp_path / "TS_1.xml"
    path.write_text(_xml(inverted=False))
    points_xyz = _points_xyz()
    reference = _warpylib(path).get_ctfs_for_particles_single(
        points_xyz, pixel_size=PIXEL_SPACING, weighted=False
    )

    ts = from_warp_xml(path, apply_local_shifts=False)
    points = _centred_zyx(points_xyz)
    n_points = points.shape[0]

    def per_tilt(value):
        return torch.as_tensor(value, dtype=torch.float32).expand(n_points, N_TILTS)

    assert torch.allclose(2 * ts.ctf.astigmatism_um, per_tilt(reference.defocus_delta))
    assert torch.allclose(
        ts.ctf.astigmatism_angle_degrees, per_tilt(reference.defocus_angle)
    )
    assert torch.allclose(
        ts.ctf.phase_shift_degrees, 180 * per_tilt(reference.phase_shift)
    )

    # square boxes only: warpylib's angle is in pixel-index space, which is the
    # physical angle only when height == width. warpylib's CTF has the
    # opposite sign.
    ctf = calculate_ctf_at_points(ts, points, (64, 64), pixel_spacing=PIXEL_SPACING)
    reference_ctf = reference.get_2d(size=(64, 64))
    assert ctf.shape == reference_ctf.shape
    assert torch.allclose(ctf, -reference_ctf, atol=1e-3)
