import numpy as np
import pytest
import torch
from torch_affine_utils.transforms_3d import Rx, Ry
from torch_ctf import CTF

from torch_cryo_image_models import (
    TiltSeries,
    calculate_defocus_at_points,
    from_warp_xml,
    load_tilt_series_images,
)

# global values of the Warp CTF node, and per-tilt grid values that replace them
WARP_CTF = {
    "Voltage": 200.0,
    "Cs": 2.1,
    "Amplitude": 0.1,
    "Defocus": 2.5,
    "DefocusDelta": 0.4,
    "DefocusAngle": 70,
    "PhaseShift": 0.5,
}
WARP_CTF_GRIDS = {
    "GridCTF": [3.0, 3.5, 4.0],
    "GridCTFDefocusDelta": [0.2, -0.1, 0.0],
    "GridCTFDefocusAngle": [10.0, 20.0, 30.0],
    "GridCTFPhase": [0.0, 0.25, 0.5],
}


def test_load_tilt_series_images_uses_path_and_indices(tmp_path):
    mrcfile = pytest.importorskip("mrcfile")
    raw = np.arange(4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    mrcfile.write(tmp_path / "stack.mrc", raw, overwrite=True)

    tilt_series = TiltSeries(
        tilt_angles=torch.tensor([0.0, 0.0]),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((2, 2)),
        image_path=tmp_path / "stack.mrc",
        image_indices=torch.tensor([3, 1]),
    )
    images = load_tilt_series_images(tilt_series)
    assert images.shape == (2, 8, 8)
    assert images.dtype == torch.float32
    assert torch.allclose(images[0], torch.as_tensor(raw[3]))
    assert torch.allclose(images[1], torch.as_tensor(raw[1]))


def test_load_tilt_series_images_without_indices_returns_full_stack(tmp_path):
    mrcfile = pytest.importorskip("mrcfile")
    raw = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
    mrcfile.write(tmp_path / "stack.mrc", raw, overwrite=True)

    tilt_series = TiltSeries(
        tilt_angles=torch.zeros(3),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((3, 2)),
        image_path=tmp_path / "stack.mrc",
    )
    images = load_tilt_series_images(tilt_series)
    assert torch.allclose(images, torch.as_tensor(raw))


def test_load_tilt_series_images_requires_image_path():
    tilt_series = TiltSeries(
        tilt_angles=torch.tensor([0.0]),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((1, 2)),
    )
    with pytest.raises(ValueError):
        load_tilt_series_images(tilt_series)


def test_aretomo_alignment_written_as_etomo_loads_the_same(tmp_path):
    """alnfile, etomofiles and both loaders share one shift and axis convention."""
    alnfile = pytest.importorskip("alnfile")
    etomofiles = pytest.importorskip("etomofiles")
    mrcfile = pytest.importorskip("mrcfile")
    rows = [(1, 84.4, 13.38, 21.8, -30.0), (2, 84.4, -5.0, 80.8, 0.0)]
    header = (
        "# AreTomo Alignment / Priims bprmMn\n# RawSize = 8 8 2\n# NumPatches = 0\n"
        "# AlphaOffset = 0.0\n# BetaOffset = 0.0\n# Thickness = 100\n"
        "# SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT\n"
    )
    (tmp_path / "ts.aln").write_text(
        header
        + "".join(
            f"{sec} {rot} 1.0 {tx} {ty} 1.0 1.0 1.0 0.0 {tilt}\n"
            for sec, rot, tx, ty, tilt in rows
        )
    )
    aln = alnfile.read(tmp_path / "ts.aln")
    xf = alnfile.df_to_xf(aln)
    assert xf.shape == (2, 2, 3)
    np.testing.assert_allclose(
        etomofiles.alignment_to_xf(aln["rot"], aln[["tx", "ty"]]), xf
    )

    etomofiles.write_xf(tmp_path / "ts.xf", xf)
    etomofiles.write_tlt(tmp_path / "ts.tlt", aln["tilt"])
    etomofiles.write_tlt(tmp_path / "ts.rawtlt", aln["tilt"])
    etomofiles.write_tlt(tmp_path / "ts.xtilt", [0.0, 0.0])
    (tmp_path / "ts.edf").write_text(
        "Setup.DatasetName=ts\nSetup.RawImageStackExt=st\nSetup.ImageRotationA=84.4\n"
    )
    mrcfile.write(tmp_path / "ts.st", np.zeros((2, 8, 8), dtype=np.float32))

    aretomo = TiltSeries.from_aretomo_output(tmp_path / "ts.aln", pixel_spacing=2.0)
    etomo = TiltSeries.from_etomo_directory(tmp_path, pixel_spacing=2.0)
    assert torch.allclose(etomo.tilt_angles, aretomo.tilt_angles)
    assert torch.allclose(etomo.tilt_axis_angle, aretomo.tilt_axis_angle, atol=1e-3)
    assert torch.allclose(
        etomo.sample_translations, aretomo.sample_translations, atol=2e-3
    )


def _warp_xml(
    n_tilts=3,
    use_tilt=None,
    grid_x_value="0",
    level_x="0",
    level_y="0",
    grid_size=(1, 1),
    grid_values=None,
    image_dimensions="4000, 4000",
    inverted="False",
    ctf=None,
    ctf_grids=None,
):
    """Minimal Warp-style tilt-series XML: per-tilt lists, CTF block, grids.

    `grid_size` is the (Width, Height) of GridMovementX/Y. `grid_values`, if
    given, maps node (x, y, z) to its (GridMovementX, GridMovementY) values;
    otherwise X is `grid_x_value` everywhere and Y is zero. `ctf` adds
    parameters to the CTF node (only PixelSize by default) and `ctf_grids` maps
    the names of 1x1 CTF grids to their values per tilt.
    """
    angles = [-30.0, 0.0, 30.0][:n_tilts]
    use_tilt = use_tilt or ["True"] * n_tilts
    if grid_values is None:
        grid_values = lambda x, y, z: (grid_x_value, 0)  # noqa: E731
    width, height = grid_size

    def lines(values):
        return "\n".join(str(v) for v in values)

    def grid(name, component):
        nodes = "".join(
            f'<Node X="{x}" Y="{y}" Z="{z}" '
            f'Value="{grid_values(x, y, z)[component]}" />'
            for z in range(n_tilts)
            for y in range(height)
            for x in range(width)
        )
        return (
            f'<{name} Width="{width}" Height="{height}" Depth="{n_tilts}">'
            f"{nodes}</{name}>\n"
        )

    ctf_params = "".join(
        f'<Param Name="{name}" Value="{value}" />'
        for name, value in {"PixelSize": 2.5, **(ctf or {})}.items()
    )
    per_tilt_grids = "".join(
        f'<{name} Width="1" Height="1" Depth="{n_tilts}">'
        + "".join(
            f'<Node X="0" Y="0" Z="{z}" Value="{value}" />'
            for z, value in enumerate(values)
        )
        + f"</{name}>\n"
        for name, values in (ctf_grids or {}).items()
    )

    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<TiltSeries "
        + (
            f'ImageDimensionsAngstrom="{image_dimensions}" '
            if image_dimensions is not None
            else ""
        )
        + f'AreAnglesInverted="{inverted}" '
        f'LevelAngleX="{level_x}" LevelAngleY="{level_y}">\n'
        f"<Angles>{lines(angles)}</Angles>\n"
        f"<UseTilt>{lines(use_tilt)}</UseTilt>\n"
        f"<AxisAngle>{lines([85.0] * n_tilts)}</AxisAngle>\n"
        f"<AxisOffsetX>{lines(10.0 * (i + 1) for i in range(n_tilts))}</AxisOffsetX>\n"
        f"<AxisOffsetY>{lines(-5.0 * (i + 1) for i in range(n_tilts))}</AxisOffsetY>\n"
        f"<CTF>{ctf_params}</CTF>\n"
        + grid("GridMovementX", 0)
        + grid("GridMovementY", 1)
        + per_tilt_grids
        + "</TiltSeries>"
    )


def test_from_warp_xml_reads_global_alignment(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(_warp_xml())

    tilt_series = from_warp_xml(path, image_path=tmp_path / "TS_1.st")
    assert torch.allclose(tilt_series.tilt_angles, torch.tensor([-30.0, 0.0, 30.0]))
    assert torch.allclose(tilt_series.tilt_axis_angle, torch.tensor([85.0] * 3))
    # (y, x) in Angstroms, straight from AxisOffsetY / AxisOffsetX
    assert torch.allclose(
        tilt_series.sample_translations,
        torch.tensor([[-5.0, 10.0], [-10.0, 20.0], [-15.0, 30.0]]),
    )
    assert tilt_series.pixel_spacing == 2.5
    assert tilt_series.image_path == tmp_path / "TS_1.st"
    # a binned stack: the pixel size is overridden, the Angstrom alignment is not
    binned = from_warp_xml(path, pixel_spacing=10.0)
    assert binned.pixel_spacing == 10.0
    assert torch.equal(binned.sample_translations, tilt_series.sample_translations)
    assert torch.equal(tilt_series.image_indices, torch.tensor([0, 1, 2]))
    # Warp tomogram z is flipped relative to stage z
    z_flip = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0]))
    assert torch.equal(tilt_series.stage2tomo, z_flip)
    assert tilt_series.provenance["loader"] == "from_warp_xml"
    assert tilt_series.provenance["source"] == str(path.resolve())
    assert tilt_series.local_shifts_2d is None
    assert tilt_series.ctf is None  # the CTF node has only a PixelSize
    assert TiltSeries.from_warp_xml(path).tilt_angles.shape == (3,)


def test_from_warp_xml_maps_level_angles(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(_warp_xml(level_x="2", level_y="-1"))

    tilt_series = from_warp_xml(path)
    # Warp projects with Ry(Angles + LevelAngleY) Rx(-LevelAngleX) on the z-flipped
    # tomogram; the level angles are per series, so they are in tomo2stage
    assert torch.allclose(tilt_series.tilt_angles, torch.tensor([-30.0, 0.0, 30.0]))
    assert torch.equal(tilt_series.x_tilts, torch.zeros(3))
    z_flip = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0]))
    warp = Ry(torch.tensor([-31.0, -1.0, 29.0])) @ Rx(torch.tensor(-2.0)) @ z_flip
    rotation = tilt_series.stage2scope @ tilt_series.tomo2stage
    assert torch.allclose(rotation, warp, atol=1e-6)


def test_from_warp_xml_drops_unused_tilts(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(_warp_xml(use_tilt=["True", "False", "True"]))

    tilt_series = from_warp_xml(path)
    assert torch.allclose(tilt_series.tilt_angles, torch.tensor([-30.0, 30.0]))
    assert torch.equal(tilt_series.image_indices, torch.tensor([0, 2]))
    assert tilt_series.sample_translations.shape == (2, 2)


def test_from_warp_xml_applies_local_grids_by_default(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(
        _warp_xml(grid_x_value="1.5")
    )  # 1x1xT grid: a constant +1.5 A shift in x

    tilt_series = from_warp_xml(path)
    assert tilt_series.local_shifts_2d is not None
    plain = from_warp_xml(path, apply_local_shifts=False)
    assert plain.local_shifts_2d is None

    point = torch.zeros(1, 3)  # the tomogram centre projects to the image centre
    shifted = tilt_series.project_points(point)
    unshifted = plain.project_points(point)
    # Warp subtracts the movement: x moves by -1.5 A, y is unchanged; (y, x) output
    assert torch.allclose(
        shifted - unshifted, torch.tensor([[[0.0, -1.5]] * 3]), atol=1e-5
    )

    custom = from_warp_xml(
        path, local_shifts_2d=lambda projected: torch.zeros_like(projected)
    )
    assert torch.allclose(custom.project_points(point), unshifted)


def test_from_warp_xml_image_size_from_stack_without_image_dimensions(tmp_path):
    """No ImageDimensionsAngstrom: the grids are placed using the image size in
    pixels from the stack header times pixel_spacing."""
    pytest.importorskip("warpxmlfile")
    mrcfile = pytest.importorskip("mrcfile")

    def values(x, y, z):
        return (10 * y + x, -(10 * y + x))

    kwargs = {"grid_size": (3, 2), "grid_values": values}
    with_dims = tmp_path / "with_dims.xml"
    with_dims.write_text(_warp_xml(image_dimensions="4000, 3000", **kwargs))
    without_dims = tmp_path / "without_dims.xml"
    without_dims.write_text(_warp_xml(image_dimensions=None, **kwargs))
    stack = tmp_path / "TS_1.mrc"  # 1600 x 1200 px at 2.5 A = 4000 x 3000 A
    mrcfile.write(stack, np.zeros((3, 1200, 1600), dtype=np.int8))

    points = torch.tensor([[0.0, 0.0, 0.0], [100.0, 700.0, -1200.0]])
    expected = from_warp_xml(with_dims).project_points(points)
    loaded = from_warp_xml(without_dims, image_path=stack)
    assert torch.allclose(loaded.project_points(points), expected, atol=1e-3)

    with pytest.raises(ValueError, match="ImageDimensionsAngstrom"):
        from_warp_xml(without_dims)
    plain = from_warp_xml(without_dims, apply_local_shifts=False)
    assert plain.local_shifts_2d is None


def test_from_warp_xml_non_square_grid_orientation(tmp_path):
    """A 3-wide x 2-high grid on a non-square image: at each node the shift is
    exactly minus that node's value, so swapping x/y or width/height fails."""
    pytest.importorskip("warpxmlfile")
    width_a, height_a = 4000.0, 3000.0
    grid_w, grid_h = 3, 2

    def values(x, y, z):  # distinct per node, per tilt and per component
        return (100 * z + 10 * y + x, -(100 * z + 10 * y + x) - 0.5)

    path = tmp_path / "TS_1.xml"
    path.write_text(
        _warp_xml(
            use_tilt=["True", "False", "True"],
            grid_size=(grid_w, grid_h),
            grid_values=values,
            image_dimensions=f"{width_a}, {height_a}",
        )
    )
    tilt_series = from_warp_xml(path)
    kept_tilts = [0, 2]  # UseTilt drops tilt 1

    # every node position, (y, x) in Angstroms relative to the image centre
    nodes = [(x, y) for y in range(grid_h) for x in range(grid_w)]
    yx = torch.tensor(
        [
            [
                y / (grid_h - 1) * height_a - height_a / 2,
                x / (grid_w - 1) * width_a - width_a / 2,
            ]
            for x, y in nodes
        ]
    )
    projected = yx[:, None, :].expand(-1, len(kept_tilts), 2)  # (n, t, 2)
    shifts = tilt_series.local_shifts_2d(projected)  # (n, t, 2) as (y, x)

    expected = torch.tensor(
        [
            [[-values(x, y, z)[1], -values(x, y, z)[0]] for z in kept_tilts]
            for x, y in nodes
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(shifts, expected, atol=1e-3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_from_warp_xml_projects_the_same_on_mps(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(
        _warp_xml(
            level_x="2",
            grid_size=(3, 2),
            grid_values=lambda x, y, z: (10 * y + x + z, x - 10 * y),
            ctf=WARP_CTF,
        )
    )
    points = torch.tensor([[0.0, 0.0, 0.0], [100.0, 700.0, -1200.0]])
    expected = from_warp_xml(path).project_points(points)
    loaded = from_warp_xml(path, device="mps")
    moved = from_warp_xml(path)
    moved.to("mps")
    for tilt_series in (loaded, moved):
        projected = tilt_series.project_points(points)
        assert projected.device.type == "mps"
        assert torch.allclose(projected.cpu(), expected, atol=1e-2)


def test_from_warp_xml_loads_ctf_grids(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(_warp_xml(ctf=WARP_CTF, ctf_grids=WARP_CTF_GRIDS))
    ts = from_warp_xml(path)
    assert isinstance(ts.ctf, CTF)
    assert torch.allclose(ts.ctf.defocus_um, torch.tensor([3.0, 3.5, 4.0]))
    # Warp's full DefocusDelta -> half of it
    assert torch.allclose(ts.ctf.astigmatism_um, torch.tensor([0.1, -0.05, 0.0]))
    assert torch.allclose(
        ts.ctf.astigmatism_angle_degrees, torch.tensor([10.0, 20.0, 30.0])
    )
    assert torch.allclose(
        ts.ctf.phase_shift_degrees, torch.tensor([0.0, 45.0, 90.0])
    )  # pi->deg
    assert ts.ctf.voltage_kev == 200.0
    assert torch.isclose(ts.ctf.spherical_aberration_mm, torch.tensor(2.1))
    assert torch.isclose(ts.ctf.amplitude_contrast_fraction, torch.tensor(0.1))


def test_from_warp_xml_ctf_excluded_tilts_and_global_values(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(
        _warp_xml(
            ctf=WARP_CTF, ctf_grids=WARP_CTF_GRIDS, use_tilt=("True", "False", "True")
        )
    )
    # the grid runs over every tilt in the file; excluded tilts are dropped after
    assert torch.allclose(from_warp_xml(path).ctf.defocus_um, torch.tensor([3.0, 4.0]))

    path.write_text(_warp_xml(ctf=WARP_CTF))
    ts = from_warp_xml(path)
    assert torch.allclose(ts.ctf.defocus_um, torch.full((3,), 2.5))
    assert torch.allclose(ts.ctf.astigmatism_um, torch.full((3,), 0.2))
    assert torch.allclose(ts.ctf.astigmatism_angle_degrees, torch.full((3,), 70.0))
    assert torch.allclose(ts.ctf.phase_shift_degrees, torch.full((3,), 90.0))


def test_from_warp_xml_absorbs_inverted_angles_into_geometry(tmp_path):
    pytest.importorskip("warpxmlfile")
    path = tmp_path / "TS_1.xml"
    path.write_text(
        _warp_xml(ctf=WARP_CTF, ctf_grids=WARP_CTF_GRIDS, level_x="3", level_y="-2")
    )
    normal = from_warp_xml(path)
    path.write_text(
        _warp_xml(
            ctf=WARP_CTF,
            ctf_grids=WARP_CTF_GRIDS,
            inverted="True",
            level_x="3",
            level_y="-2",
        )
    )
    with pytest.warns(UserWarning, match="AreAnglesInverted"):
        inverted = from_warp_xml(path)
    assert torch.allclose(inverted.tilt_angles, -normal.tilt_angles)
    points = torch.tensor([[300.0, -800.0, 1200.0], [-500.0, 400.0, -900.0]])
    # same image positions, opposite height: Warp's inverted defocus gradient
    assert torch.allclose(
        inverted.project_points(points), normal.project_points(points), atol=1e-3
    )
    assert torch.allclose(inverted.scope_z(points), -normal.scope_z(points), atol=1e-3)
    d_normal = calculate_defocus_at_points(normal, points) - normal.ctf.defocus_um
    d_inverted = calculate_defocus_at_points(inverted, points) - inverted.ctf.defocus_um
    assert torch.allclose(d_inverted, -d_normal, atol=1e-6)
