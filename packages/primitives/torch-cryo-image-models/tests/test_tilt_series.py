import numpy as np
import pytest
import torch
from torch_affine_utils.transforms_3d import Rx, Rz, T
from torch_ctf import CTF

from torch_cryo_image_models import Exposure, MovementGrid, TiltSeries

needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an Apple GPU"
)


def make_ctf():
    return CTF(
        defocus_um=torch.tensor(3.0),
        voltage_kev=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
        amplitude_contrast_fraction=torch.tensor(0.07),
        phase_shift_degrees=torch.tensor(0.0),
        astigmatism_um=torch.tensor(0.0),
        astigmatism_angle_degrees=torch.tensor(0.0),
    )


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make_tilt_series(device="cpu"):
    tilt_angles = torch.tensor([-30.0, 0.0, 30.0])
    tilt_axis_angle = torch.tensor(0.0)
    sample_translations = torch.zeros((3, 2))
    return TiltSeries(
        tilt_angles=tilt_angles,
        tilt_axis_angle=tilt_axis_angle,
        sample_translations=sample_translations,
        device=device,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_construction(device):
    ts = make_tilt_series(device)
    assert ts.tilt_angles.shape == (3,)
    assert ts.tilt_angles.dtype == torch.float32
    assert device in str(ts.tilt_angles.device)
    assert ts.image_path is None
    assert ts.image_indices is None
    with pytest.raises(ValueError, match="pixel_spacing is not set"):
        _ = ts.pixel_spacing


def test_projection_matrix_identity_at_zero_geometry():
    ts = TiltSeries(
        tilt_angles=torch.tensor([0.0]),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((1, 2)),
    )
    assert torch.allclose(ts.projection_matrices[0], torch.eye(4), atol=1e-6)


def test_x_tilt_rotates_about_x_axis():
    # A pure x-axis tilt (no stage tilt / no in-plane angle) must rotate points
    # about the X axis: the X coordinate is invariant, while (z, y) mix.
    ts = TiltSeries(
        tilt_angles=torch.tensor([0.0]),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((1, 2)),
        x_tilts=90.0,
    )
    rot = ts.projection_matrices[0, :3, :3]  # zyx rotation block
    # point on the X axis (z=0, y=0, x=1) is unchanged by a rotation about X
    x_axis = torch.tensor([0.0, 0.0, 1.0])
    assert torch.allclose(rot @ x_axis, x_axis, atol=1e-6)
    # a point on the Y axis (z=0, y=1, x=0) maps onto the Z axis under a +90 deg turn
    y_axis = torch.tensor([0.0, 1.0, 0.0])
    mapped = rot @ y_axis
    assert torch.allclose(mapped[2], torch.tensor(0.0), atol=1e-6)  # x stays 0
    assert torch.isclose(torch.linalg.norm(mapped), torch.tensor(1.0), atol=1e-6)


def test_stage2scope_is_pure_rotation():
    ts = TiltSeries(
        tilt_angles=torch.tensor([-30.0, 0.0, 30.0]),
        tilt_axis_angle=torch.tensor([10.0, -5.0, 20.0]),
        sample_translations=torch.rand((3, 2)) * 10,
        x_tilts=torch.tensor([-0.4, 0.1, 0.3]),
    )
    m = ts.stage2scope
    assert m.shape == (3, 4, 4)
    # translation column is exactly zero
    assert torch.allclose(m[:, :3, 3], torch.zeros(3, 3), atol=1e-6)
    # 3x3 rotation block is orthogonal: R @ R.T == I
    rot = m[:, :3, :3]
    eye = torch.eye(3).expand(3, 3, 3)
    assert torch.allclose(rot @ rot.transpose(-1, -2), eye, atol=1e-5)


def test_scope2detector_only_mixes_yx():
    ts = TiltSeries(
        tilt_angles=torch.tensor([0.0]),
        tilt_axis_angle=torch.tensor([37.0]),
        sample_translations=torch.tensor([[3.0, -2.0]]),
    )
    m = ts.scope2detector[0]
    # z row: output z depends only on input z, unit coefficient, no shift
    assert torch.allclose(m[0], torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6)
    # no y/x output depends on z input
    assert torch.allclose(m[1:3, 0], torch.zeros(2), atol=1e-6)
    # y/x block is a proper 2D rotation (orthogonal) plus the known shift
    rot_yx = m[1:3, 1:3]
    assert torch.allclose(rot_yx @ rot_yx.T, torch.eye(2), atol=1e-5)
    assert torch.allclose(m[1:3, 3], torch.tensor([3.0, -2.0]), atol=1e-6)


def test_inverse_transforms():
    ts = TiltSeries(
        tilt_angles=torch.tensor([-30.0, 0.0, 30.0]),
        tilt_axis_angle=torch.tensor([10.0, -5.0, 20.0]),
        sample_translations=torch.tensor([[4.0, -3.0], [0.0, 7.0], [-6.0, 2.0]]),
        x_tilts=torch.tensor([-0.4, 0.1, 0.3]),
        stage2tomo=T(torch.tensor([1.0, -2.0, 3.0]), device="cpu")
        @ Rz(torch.tensor(40.0), device="cpu"),
    )
    for forward, inverse in (
        ("stage2scope", "scope2stage"),
        ("scope2detector", "detector2scope"),
        ("stage2tomo", "tomo2stage"),
    ):
        product = getattr(ts, forward) @ getattr(ts, inverse)
        assert not torch.allclose(getattr(ts, forward), torch.eye(4))
        assert torch.allclose(product, torch.eye(4).expand_as(product), atol=1e-5)


def test_stage2tomo_default_is_identity():
    ts = make_tilt_series()
    assert torch.equal(ts.stage2tomo, torch.eye(4))
    points = torch.tensor([[0.0, 7.0, -4.0], [1.0, -2.0, 3.0]])
    explicit = make_tilt_series()
    explicit.stage2tomo = torch.eye(4)
    assert torch.allclose(ts.project_points(points), explicit.project_points(points))


def test_stage2tomo_translation_shifts_projection():
    # stage2tomo = T(shift): a stage-space point p has tomogram coordinate
    # p + shift, so the tomogram point 0 is the stage point -shift.
    shift_zyx = torch.tensor([2.0, -3.0, 5.0])
    ts = make_tilt_series()
    ts.stage2tomo = T(shift_zyx, device="cpu")
    origin = torch.tensor([[0.0, 0.0, 0.0]])
    assert torch.allclose(
        ts.project_points(origin),
        make_tilt_series().project_points(-shift_zyx[None]),
        atol=1e-5,
    )


def test_stage2tomo_rotation_matches_manual_transform():
    stage2tomo = Rz(torch.tensor(90.0), device="cpu")
    ts = make_tilt_series()
    ts.stage2tomo = stage2tomo
    point_tomo = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    point_stage = (point_tomo @ torch.linalg.inv(stage2tomo).T)[:, :3]
    assert torch.allclose(
        ts.project_points(point_tomo[:, :3]),
        make_tilt_series().project_points(point_stage),
        atol=1e-5,
    )


def test_tomo2stage_setter_stores_the_inverse():
    ts = make_tilt_series()
    tomo2stage = T(torch.tensor([1.0, 2.0, 3.0])) @ Rx(torch.tensor(20.0))
    ts.tomo2stage = tomo2stage
    assert torch.allclose(ts.tomo2stage, tomo2stage, atol=1e-6)
    assert torch.allclose(ts.stage2tomo, torch.linalg.inv(tomo2stage), atol=1e-6)


def test_x_tilts_are_per_tilt():
    assert make_tilt_series().x_tilts.shape == (3,)
    ts = TiltSeries(
        torch.tensor([-30.0, 0.0, 30.0]), torch.tensor(0.0), torch.zeros(3, 2), 2.0
    )
    assert torch.equal(ts.x_tilts, torch.full((3,), 2.0))


def test_image_shifts_are_where_the_tomogram_origin_lands():
    ts = make_tilt_series()
    ts.sample_translations = torch.tensor([[4.0, -3.0], [0.0, 7.0], [-6.0, 2.0]])
    ts.scales = torch.tensor([1.02, 1.0, 0.99])
    assert torch.allclose(ts.image_shifts, ts.sample_translations)
    ts.stage2tomo = T(torch.tensor([30.0, -20.0, 10.0])) @ Rz(torch.tensor(25.0))
    origin = ts.project_points(torch.zeros(1, 3))[0]
    assert torch.allclose(ts.image_shifts, origin, atol=1e-4)
    assert not torch.allclose(ts.image_shifts, ts.sample_translations)


@pytest.mark.parametrize("device", DEVICES)
def test_project_points_origin(device):
    ts = make_tilt_series(device)
    points_zyx = torch.tensor([[0.0, 0.0, 0.0]], device=device)
    projected_yx = ts.project_points(points_zyx)
    assert projected_yx.shape == (1, 3, 2)
    assert projected_yx.dtype == torch.float32
    assert device in str(projected_yx.device)
    assert torch.allclose(projected_yx, torch.zeros_like(projected_yx), atol=1e-5)


def test_project_points_value_at_zero_tilt():
    ts = make_tilt_series()
    points = torch.tensor([[0.0, 7.0, -4.0], [5.0, -1.0, 2.0], [-3.0, 0.5, 6.0]])
    projected_yx = ts.project_points(points)
    assert projected_yx.shape == (3, 3, 2)
    # tilt index 1 has tilt_angle == 0, so the in-plane (y, x) is preserved
    assert torch.allclose(projected_yx[:, 1], points[:, 1:], atol=1e-5)


@pytest.mark.parametrize(
    ("tilt_angle", "x_tilt", "expected_yx"),
    [
        (90.0, 0.0, [5.0, 3.0]),  # +z turns onto +x
        (0.0, 90.0, [-3.0, 7.0]),  # +y turns onto +z, so +z onto -y
        (90.0, 90.0, [-3.0, 5.0]),  # the x tilt first, then the stage tilt
    ],
)
def test_project_points_tilt_directions(tilt_angle, x_tilt, expected_yx):
    ts = TiltSeries(
        tilt_angles=torch.tensor([tilt_angle]),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((1, 2)),
        x_tilts=x_tilt,
    )
    projected_yx = ts.project_points(torch.tensor([[3.0, 5.0, 7.0]]))
    assert torch.allclose(projected_yx[0, 0], torch.tensor(expected_yx), atol=1e-5)


def test_project_points_output_zyxw_round_trips_to_stage_space():
    ts = make_tilt_series()
    point_stage = torch.tensor([[0.0, 7.0, -4.0]])
    zyxw = ts.project_points(point_stage, output_zyxw=True)
    assert zyxw.shape == (1, 3, 4)

    # dropping to yx must match the default (2D) output exactly
    yx = ts.project_points(point_stage)
    assert torch.allclose(zyxw[..., [1, 2]], yx, atol=1e-6)

    # round trip: detector2scope then scope2stage recovers the original point
    recovered = ts.scope2stage @ ts.detector2scope @ zyxw[..., None]
    recovered = recovered[..., :3, 0]  # (n_points, n_tilts, 3)
    expected = point_stage[:, None, :].expand(-1, 3, -1)
    assert torch.allclose(recovered, expected, atol=1e-4)


def test_project_points_local_shifts_applied_in_stage_space():
    ts_shifted = make_tilt_series()
    ts_unshifted = make_tilt_series()
    point = torch.tensor([[0.0, 7.0, -4.0]])
    shift = torch.tensor([1.0, -2.0, 3.0])

    def shift_fn(points_stage):
        return shift.expand_as(points_stage)

    ts_shifted.local_shifts = shift_fn
    shifted = ts_shifted.project_points(point)
    expected = ts_unshifted.project_points(point + shift)
    assert torch.allclose(shifted, expected, atol=1e-5)


def test_project_points_local_shifts_2d_applied_per_tilt():
    ts_shifted = make_tilt_series()
    ts_unshifted = make_tilt_series()
    point = torch.tensor([[0.0, 7.0, -4.0]])
    shift = torch.tensor([1.0, -2.0])

    def shift_fn(projected_yx):
        return shift.expand_as(projected_yx)

    ts_shifted.local_shifts_2d = shift_fn
    shifted = ts_shifted.project_points(point)
    unshifted = ts_unshifted.project_points(point)
    assert torch.allclose(shifted, unshifted + shift, atol=1e-5)


def test_project_points_output_zyxw_applies_the_2d_shifts_to_yx():
    ts = make_tilt_series()
    points = torch.tensor([[0.0, 7.0, -4.0], [50.0, 300.0, -200.0]])
    unshifted = ts.project_points(points, output_zyxw=True)
    ts.local_shifts_2d = MovementGrid(torch.randn(3, 2, 3, 3) * 20, (3000.0, 4000.0))
    zyxw = ts.project_points(points, output_zyxw=True)
    assert torch.allclose(zyxw[..., 1:3], ts.project_points(points), atol=1e-4)
    assert torch.equal(zyxw[..., [0, 3]], unshifted[..., [0, 3]])


def test_pixel_spacing_setter():
    ts = make_tilt_series()
    with pytest.raises(ValueError, match="pixel_spacing is not set"):
        _ = ts.pixel_spacing
    ts.pixel_spacing = 3.5
    assert ts.pixel_spacing == 3.5
    ts.pixel_spacing = None
    with pytest.raises(ValueError, match="pixel_spacing is not set"):
        _ = ts.pixel_spacing


def test_device_move():
    ts = make_tilt_series("cpu")
    ts.to("meta")
    for name in (
        "tilt_angles",
        "tilt_axis_angle",
        "sample_translations",
        "x_tilts",
        "scales",
        "stage2tomo",
    ):
        assert getattr(ts, name).device.type == "meta", name


def test_device_move_takes_the_shift_fields_and_exposures():
    def field(base=None):
        return MovementGrid(torch.randn(3, 2, 3, 3), (3000.0, 4000.0), base)

    ts = make_tilt_series()
    ts.local_shifts = torch.nn.Linear(3, 3)
    ts.local_shifts_2d = field(base=field())
    ts.exposures = [
        Exposure(
            pixel_spacing=1.0,
            dose_per_frame=torch.ones(3),
            ctf=make_ctf(),
            frame_shifts=torch.zeros(3, 2),
            local_shifts_2d=field(),
        )
        for _ in range(3)
    ]
    original = ts.copy()  # shares the 2D field and the exposures
    ts.to("meta")
    assert ts.local_shifts.weight.device.type == "meta"
    assert ts.local_shifts_2d.nodes.device.type == "meta"
    assert ts.local_shifts_2d.base.nodes.device.type == "meta"
    for exposure in ts.exposures:
        assert exposure.dose_per_frame.device.type == "meta"
        assert exposure.ctf.defocus_um.device.type == "meta"
        assert exposure.frame_shifts.device.type == "meta"
        assert exposure.local_shifts_2d.nodes.device.type == "meta"
    # moving one series leaves the other usable
    assert original.local_shifts_2d.nodes.device.type == "cpu"
    assert original.local_shifts_2d.base.nodes.device.type == "cpu"
    assert original.exposures[0].ctf.defocus_um.device.type == "cpu"


def test_device_move_leaves_plain_functions_as_they_are():
    ts = make_tilt_series()
    ts.local_shifts = ts.local_shifts_2d = shift = torch.zeros_like
    ts.to("meta")
    assert ts.local_shifts is shift and ts.local_shifts_2d is shift


@needs_mps
def test_float64_input_on_mps():
    ts = TiltSeries(
        tilt_angles=np.array([-30.0, 0.0, 30.0]),
        tilt_axis_angle=np.array(85.0),
        sample_translations=np.zeros((3, 2)),
        device="mps",
    )
    ts.tomo2stage = torch.eye(4, dtype=torch.float64)
    projected = ts.project_points(np.array([[10.0, 20.0, 30.0]]))
    assert projected.device.type == "mps" and projected.dtype == torch.float32


@pytest.mark.parametrize(
    ("sec", "dark_frames", "image_indices"),
    [
        pytest.param([1, 2, 3], [], [0, 1, 2], id="raw-from-1"),
        pytest.param([0, 1, 2], [], [0, 1, 2], id="raw-from-0"),
        pytest.param([2, 3, 5], [(0, 1), (3, 4)], [1, 2, 4], id="raw-from-1-dark"),
        pytest.param([1, 2, 4], [(0, 0), (3, 3)], [1, 2, 4], id="raw-from-0-dark"),
        # a stack that is not in tilt order: dark position and section differ
        pytest.param([4, 0, 2], [(0, 1), (3, 3)], [4, 0, 2], id="raw-unsorted-dark"),
        pytest.param([0, 1, 2], [(0, 0), (3, 3)], [1, 2, 4], id="kept-from-0-dark"),
        pytest.param([1, 2, 3], [(0, 1), (3, 4)], [1, 2, 4], id="kept-from-1-dark"),
    ],
)
def test_from_aretomo_output(tmp_path, sec, dark_frames, image_indices):
    pytest.importorskip("alnfile")

    dark_lines = "".join(
        f"# DarkFrame = {position:4d} {section:4d} -60.00\n"
        for position, section in dark_frames
    )
    aln = (
        "# AreTomo Alignment / Priims bprmMn\n"
        f"# RawSize = 16 16 {len(sec) + len(dark_frames)}\n"
        "# NumPatches = 0\n"
        f"{dark_lines}"
        "# AlphaOffset =     0.00\n"
        "# BetaOffset =      0.00\n"
        "# SEC     ROT      GMAG     TX       TY     SMEAN   SFIT  SCALE  BASE   TILT\n"
        f"{sec[0]:5d} 0.0000  1.00000   1.000   2.000 1.00  1.00  1.00  0.00  -30.00\n"
        f"{sec[1]:5d} 0.0000  1.00000   0.000   0.000 1.00  1.00  1.00  0.00    0.00\n"
        f"{sec[2]:5d} 0.0000  1.00000  -1.000  -2.000 1.00  1.00  1.00  0.00   30.00\n"
    )
    aln_path = tmp_path / "ts.aln"
    aln_path.write_text(aln)

    pixel_spacing = 2.0
    ts = TiltSeries.from_aretomo_output(aln_path, pixel_spacing=pixel_spacing)

    assert torch.allclose(ts.tilt_angles, torch.tensor([-30.0, 0.0, 30.0]))
    assert torch.allclose(ts.tilt_axis_angle, torch.zeros(3))
    # tx/ty are stored as (y, x) in Angstroms == (ty, tx) * pixel_spacing
    expected = torch.tensor([[2.0, 1.0], [0.0, 0.0], [-2.0, -1.0]]) * pixel_spacing
    assert torch.allclose(ts.sample_translations, expected)
    # image loading metadata: never read here, only resolved
    assert ts.image_path == aln_path.with_suffix(".mrc")
    assert torch.equal(ts.image_indices, torch.tensor(image_indices))
    assert ts.pixel_spacing == pixel_spacing
    assert ts.provenance["loader"] == "from_aretomo_output"


def write_etomo_directory(
    path, xf, xtilt=(0.0, 0.0, 0.0), tilt_axis_angle=0.0, xaxistilt=None
):
    """Three-view ETOMO project; `xf` rows are A11 A12 A21 A22 DX DY."""
    mrcfile = pytest.importorskip("mrcfile")
    if xaxistilt is not None:
        (path / "tilt.com").write_text(f"$tilt\nXAXISTILT {xaxistilt}\n")
    (path / "ts.edf").write_text(
        "Setup.DatasetName=ts\nSetup.RawImageStackExt=st\n"
        f"Setup.ImageRotationA={tilt_axis_angle}\n"
    )
    (path / "ts.tlt").write_text("-30.0\n0.0\n30.0\n")
    (path / "ts.rawtlt").write_text("-30.0\n0.0\n30.0\n")
    np.savetxt(path / "ts.xtilt", xtilt)
    np.savetxt(path / "ts.xf", xf)
    # etomofiles.read() reads the MRC header to determine image count, even
    # though torch_cryo_image_models never reads the pixel data itself.
    images = np.zeros((3, 16, 16), dtype=np.float32)
    mrcfile.write(path / "ts.st", images, overwrite=True)


def test_from_etomo_directory(tmp_path):
    pytest.importorskip("etomofiles")
    shifts_xy = [[1.0, 2.0], [0.0, 0.0], [-1.0, -2.0]]
    write_etomo_directory(tmp_path, xf=[[1.0, 0.0, 0.0, 1.0, *d] for d in shifts_xy])

    pixel_spacing = 2.0
    ts = TiltSeries.from_etomo_directory(tmp_path, pixel_spacing=pixel_spacing)

    assert torch.allclose(ts.tilt_angles, torch.tensor([-30.0, 0.0, 30.0]))
    assert torch.allclose(ts.tilt_axis_angle, torch.zeros(3))
    expected = torch.tensor([[-4.0, -2.0], [0.0, 0.0], [4.0, 2.0]])
    assert torch.allclose(ts.sample_translations, expected)
    assert torch.allclose(ts.x_tilts, torch.zeros(3))
    # image loading metadata: never read here, only resolved
    assert ts.image_path == tmp_path / "ts.st"
    assert ts.image_indices is not None
    assert ts.image_indices.shape == (3,)
    assert ts.pixel_spacing == pixel_spacing
    assert ts.provenance["loader"] == "from_etomo_directory"


def test_from_etomo_directory_moves_the_mean_x_tilt_into_stage2tomo(tmp_path):
    """Each view's x-tilt is xtilt_i - XAXISTILT (IMOD tilt's rule); the mean
    goes in stage2tomo, and the projection is the same as with it per view."""
    pytest.importorskip("etomofiles")
    xtilt = np.array([1.2, 1.5, 2.1])
    write_etomo_directory(
        tmp_path, xf=[[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 3, xtilt=xtilt, xaxistilt=0.8
    )

    ts = TiltSeries.from_etomo_directory(tmp_path, pixel_spacing=2.0)
    per_view = torch.tensor(xtilt - 0.8, dtype=torch.float32)
    assert torch.allclose(ts.x_tilts, per_view - per_view.mean(), atol=1e-5)
    assert torch.allclose(ts.tomo2stage, Rx(per_view.mean()), atol=1e-6)
    expected = TiltSeries(ts.tilt_angles, ts.tilt_axis_angle, ts.sample_translations)
    expected.x_tilts = per_view
    points = torch.tensor([[100.0, -200.0, 300.0], [-50.0, 80.0, 20.0]])
    assert torch.allclose(
        ts.project_points(points), expected.project_points(points), atol=1e-3
    )


def test_from_etomo_directory_aligns_images_like_xf(tmp_path):
    """detector2scope moves an image point as its view's .xf does, whatever the
    nominal tilt axis in the .edf."""
    pytest.importorskip("etomofiles")
    angles = [83.5, 84.0, 84.5]
    cos, sin = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
    shifts_xy = np.array([[3.0, -7.0], [0.0, 0.0], [-11.0, 5.0]])
    write_etomo_directory(
        tmp_path,
        xf=np.column_stack([cos, sin, -sin, cos, shifts_xy]),
        tilt_axis_angle=80.0,
    )

    pixel_spacing = 2.0
    ts = TiltSeries.from_etomo_directory(tmp_path, pixel_spacing=pixel_spacing)
    assert torch.allclose(ts.tilt_axis_angle, torch.tensor(angles))

    x, y = 2000.0, -1500.0  # pixels from the image centre
    aligned_x = cos * x + sin * y + shifts_xy[:, 0]
    aligned_y = -sin * x + cos * y + shifts_xy[:, 1]
    expected = torch.as_tensor(np.stack([aligned_y, aligned_x], -1) * pixel_spacing)
    point_zyxw = torch.tensor([0.0, y * pixel_spacing, x * pixel_spacing, 1.0])
    aligned = (ts.detector2scope @ point_zyxw)[:, 1:3]
    assert torch.allclose(aligned, expected.float(), atol=1e-2)


def test_from_etomo_directory_raises_without_xf_for_a_kept_view(tmp_path):
    pytest.importorskip("etomofiles")
    write_etomo_directory(tmp_path, xf=[[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 2)
    with pytest.raises(ValueError, match=r"no \.xf transform for view\(s\) 3"):
        TiltSeries.from_etomo_directory(tmp_path, pixel_spacing=2.0)

    # an excluded view is dropped, so it does not need one
    with open(tmp_path / "ts.edf", "a") as edf:
        edf.write("Setup.AxisA.ExcludeProjections=3\n")
    ts = TiltSeries.from_etomo_directory(tmp_path, pixel_spacing=2.0)
    assert torch.equal(ts.image_indices, torch.tensor([0, 1]))


@pytest.mark.parametrize("pixel_spacing", [None, 3.5])
def test_copy(pixel_spacing):
    ts = make_tilt_series()
    ts.pixel_spacing = pixel_spacing
    ts.image_indices = torch.tensor([2, 0, 1])
    ts.sample_translations.requires_grad_(True)
    copied = ts.copy()

    assert copied is not ts
    assert copied._pixel_spacing == pixel_spacing
    assert copied.image_path == ts.image_path
    assert copied.device == ts.device
    assert not copied.sample_translations.requires_grad
    for name in (
        "tilt_angles",
        "tilt_axis_angle",
        "sample_translations",
        "x_tilts",
        "scales",
        "stage2tomo",
        "image_indices",
    ):
        original, new = getattr(ts, name), getattr(copied, name)
        assert torch.equal(new, original.detach())
        assert new.data_ptr() != original.data_ptr()

    copied.tilt_angles[0] = 99.0
    copied.image_indices[0] = 99
    assert ts.tilt_angles[0] == -30.0
    assert ts.image_indices[0] == 2


def test_copy_without_image_indices():
    assert make_tilt_series().copy().image_indices is None


def test_scales_default_to_one():
    ts = make_tilt_series()
    assert torch.equal(ts.scales, torch.tensor(1.0))


@pytest.mark.parametrize("scales", [1.03, [1.05, 1.0, 0.97]])
def test_scales_scale_projections_about_the_shifted_detector_center(scales):
    tilt_angles = torch.tensor([-30.0, 0.0, 30.0])
    shifts = torch.tensor([[5.0, -3.0], [0.0, 0.0], [2.0, 1.0]])
    unscaled = TiltSeries(tilt_angles, torch.tensor(85.0), shifts)
    scaled = TiltSeries(tilt_angles, torch.tensor(85.0), shifts, scales=scales)
    points = torch.tensor([[100.0, 300.0, -200.0], [-50.0, -400.0, 250.0]])
    expected = (unscaled.project_points(points) - shifts) * torch.as_tensor(
        scales
    ).reshape(-1, 1) + shifts
    assert torch.allclose(scaled.project_points(points), expected, atol=1e-3)


def test_scales_round_trip_to_stage_space():
    ts = make_tilt_series()
    ts.scales = torch.tensor([1.05, 1.0, 0.97])
    point_stage = torch.tensor([[2.0, 7.0, -4.0]])
    zyxw = ts.project_points(point_stage, output_zyxw=True)
    recovered = (ts.scope2stage @ ts.detector2scope @ zyxw[..., None])[..., :3, 0]
    assert torch.allclose(recovered, point_stage[:, None].expand(-1, 3, -1), atol=1e-4)


def test_movement_grid_passes_through_its_nodes_and_adds_to_its_base():
    nodes = torch.randn(1, 2, 3, 3, requires_grad=True)
    yx = torch.tensor([[[-150.0, -200.0]], [[0.0, 200.0]]])  # corner, right edge
    shifts = MovementGrid(nodes, (300.0, 400.0))(yx)
    # nodes hold (x, y) movements, which are subtracted from (y, x) positions
    expected = -torch.stack([nodes[:, :, 0, 0], nodes[:, :, 1, 2]]).flip(-1)
    assert torch.allclose(shifts, expected, atol=1e-5)
    shifts.sum().backward()
    assert nodes.grad.abs().sum() > 0

    twice = MovementGrid(nodes, (300.0, 400.0), base=MovementGrid(nodes, (300, 400)))
    assert torch.allclose(twice(yx), 2 * shifts, atol=1e-5)


def test_movement_grid_moves_a_whole_image_the_same():
    movement = torch.randn(3, 2) * 20
    ts = make_tilt_series()
    points = torch.randn(20, 3) * 500
    before = ts.project_points(points)
    nodes = movement[..., None, None].expand(3, 2, 3, 3)
    ts.local_shifts_2d = MovementGrid(nodes, (3000.0, 4000.0))
    moved = ts.project_points(points) - before
    assert torch.allclose(moved, -movement.flip(-1).expand(20, 3, 2), atol=1e-3)
