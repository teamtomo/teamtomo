from dataclasses import fields, replace

import pytest
import torch
from torch_affine_utils.transforms_3d import Rx, Ry, T
from torch_ctf import CTF, calculate_ctf_2d

from torch_cryo_image_models import (
    Exposure,
    TiltSeries,
    calculate_ctf_at_points,
    calculate_defocus_at_points,
    calculate_defocus_gradient,
)

ANGLES = torch.tensor([-30.0, 0.0, 30.0])
# a levelled, recentred and z-flipped tomogram, as a loader or a fit may set
Z_FLIP = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0]))
STAGE2TOMO = (
    T([200.0, -100.0, 300.0]) @ Z_FLIP @ Rx(torch.tensor(4.0)) @ Ry(torch.tensor(-3.0))
).float()


def _ctf(**overrides):
    parameters = {
        "defocus_um": torch.tensor([3.0, 3.2, 3.4]),
        "voltage_kev": torch.tensor(300.0),
        "spherical_aberration_mm": torch.tensor(2.7),
        "amplitude_contrast_fraction": torch.tensor(0.07),
        "phase_shift_degrees": torch.tensor([0.0, 30.0, 90.0]),
        "astigmatism_um": torch.tensor([0.05, -0.03, 0.0]),
        "astigmatism_angle_degrees": torch.tensor([20.0, 60.0, -45.0]),
    }
    return CTF(**{**parameters, **overrides})


def _tilt_series(ctf=None):
    return TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor([85.0, 85.0, 85.0]),
        sample_translations=torch.zeros(3, 2),
        ctf=ctf,
    )


def _with_ctf(**overrides):
    return _tilt_series(_ctf(**overrides))


def test_scope_z_is_z_of_the_projected_zyxw():
    """Also with a stage2tomo that rotates, flips and translates."""
    ts = _tilt_series()
    ts.stage2tomo = STAGE2TOMO
    points = torch.tensor([[100.0, -200.0, 300.0], [0.0, 0.0, 1000.0]])
    projected = ts.project_points(points, output_zyxw=True)
    assert torch.allclose(ts.scope_z(points), projected[..., 0], atol=1e-3)


def test_scope_z_is_z_after_stage2scope():
    ts = _tilt_series()
    points = torch.tensor([[100.0, -200.0, 300.0], [0.0, 0.0, 1000.0]])
    expected = (ts.stage2scope[:, :3, :3] @ points.T)[:, 0, :].T
    assert torch.allclose(ts.scope_z(points), expected, atol=1e-3)
    # at zero tilt the height of a point is its stage z
    assert torch.allclose(ts.scope_z(points)[:, 1], points[:, 0])


def test_defocus_at_points_reference_plane_and_gradient_sign():
    ts = _with_ctf()
    defocus_um = ts.ctf.defocus_um
    centre = torch.zeros(1, 3)
    assert torch.allclose(calculate_defocus_at_points(ts, centre)[0], defocus_um)
    # +z (towards the source) is less underfocus; at zero tilt by exactly z
    above = torch.tensor([[500.0, 0.0, 0.0]])  # 500 A = 0.05 um
    defocus = calculate_defocus_at_points(ts, above)[0]
    assert torch.isclose(defocus[1], defocus_um[1] - 0.05)
    # a point off the tilt axis: same defocus at zero tilt, different when tilted
    off_axis = torch.tensor([[0.0, 0.0, 1000.0]])
    d = calculate_defocus_at_points(ts, off_axis)[0]
    assert torch.isclose(d[1], defocus_um[1])
    assert not torch.isclose(d[0], defocus_um[0])


@pytest.mark.parametrize("stage2tomo", [None, STAGE2TOMO])
def test_defocus_gradient_is_the_change_of_defocus_across_the_detector(stage2tomo):
    """A step over the central plane changes the defocus by the gradient times
    the step's displacement on the detector, whatever the geometry."""
    ts = TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor([85.0, 86.0, 84.0]),
        sample_translations=torch.tensor([[10.0, -20.0], [0.0, 0.0], [30.0, 5.0]]),
        x_tilts=5.0,
        scales=torch.tensor([1.01, 1.0, 0.99]),
        stage2tomo=stage2tomo,
        ctf=_ctf(),
    )
    gradient = calculate_defocus_gradient(ts)
    start = torch.tensor([[0.0, 300.0, -200.0]])
    points = torch.cat(
        [start, start + torch.tensor([[0.0, 50.0, 0.0], [0.0, 0.0, 50.0]])]
    )
    detector = ts.project_points(points)  # (3, n_tilts, 2), Angstroms
    defocus = calculate_defocus_at_points(ts, points)  # micrometres
    for step in (1, 2):
        expected = 1e-4 * (gradient * (detector[step] - detector[0])).sum(-1)
        torch.testing.assert_close(defocus[step] - defocus[0], expected)


def test_defocus_gradient_is_tan_tilt_across_the_axis_and_flips_with_it():
    ts = TiltSeries(ANGLES, torch.tensor(0.0), torch.zeros(3, 2))
    gradient = calculate_defocus_gradient(ts)
    tan = torch.tan(torch.deg2rad(ANGLES))
    torch.testing.assert_close(gradient[:, 0], torch.zeros(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(gradient[:, 1].abs(), tan.abs())
    assert gradient[0, 1] * gradient[2, 1] < 0
    flipped = TiltSeries(ANGLES, torch.tensor(-180.0), torch.zeros(3, 2))
    torch.testing.assert_close(
        calculate_defocus_gradient(flipped), -gradient, atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("image_shape", [(32, 40), (33, 31)])
def test_ctf_at_points_matches_torch_ctf(image_shape):
    ts = _with_ctf()
    ctf = ts.ctf
    points = torch.tensor([[200.0, 100.0, -300.0], [-400.0, 50.0, 800.0]])
    ctfs = calculate_ctf_at_points(
        ts, points, image_shape=image_shape, pixel_spacing=4.0
    )
    h, w = image_shape
    assert ctfs.shape == (2, 3, h, w // 2 + 1)
    defocus = calculate_defocus_at_points(ts, points)
    for p in range(2):
        for t in range(3):
            expected = calculate_ctf_2d(
                defocus=defocus[p, t],
                astigmatism=ctf.astigmatism_um[t],
                astigmatism_angle=ctf.astigmatism_angle_degrees[t],
                voltage=300.0,
                spherical_aberration=2.7,
                amplitude_contrast=0.07,
                phase_shift=ctf.phase_shift_degrees[t],
                pixel_size=4.0,
                image_shape=image_shape,
                rfft=True,
                fftshift=False,
            )
            assert torch.allclose(ctfs[p, t], expected, atol=1e-5)
    # torch-ctf sign: -amplitude_contrast at zero frequency without phase shift
    assert torch.isclose(ctfs[0, 0, 0, 0], torch.tensor(-0.07), atol=1e-6)
    full = calculate_ctf_at_points(ts, points, image_shape, 4.0, rfft=False)
    assert full.shape == (2, 3, h, w)


def test_scalar_ctf_fields_are_shared_by_all_tilts():
    point = torch.tensor([[100.0, 200.0, 300.0]])
    per_tilt = _with_ctf(
        phase_shift_degrees=torch.full((3,), 20.0),
        astigmatism_um=torch.full((3,), 0.02),
        astigmatism_angle_degrees=torch.full((3,), 15.0),
    )
    scalar = _with_ctf(
        phase_shift_degrees=torch.tensor(20.0),
        astigmatism_um=torch.tensor(0.02),
        astigmatism_angle_degrees=torch.tensor(15.0),
    )
    assert torch.allclose(
        calculate_ctf_at_points(per_tilt, point, (16, 16), 3.0),
        calculate_ctf_at_points(scalar, point, (16, 16), 3.0),
    )


def test_ctf_fields_must_be_scalar_or_per_tilt():
    with pytest.raises(ValueError, match="defocus_um"):
        _with_ctf(defocus_um=torch.tensor([3.0, 3.2]))
    ts = _tilt_series()
    with pytest.raises(ValueError, match="phase_shift_degrees"):
        ts.ctf = _ctf(phase_shift_degrees=torch.zeros(3, 1))
    ts.ctf = _ctf()  # assigning is checked like the constructor argument
    assert torch.equal(ts.ctf.defocus_um, _ctf().defocus_um)


def test_negative_astigmatism_is_positive_at_angle_plus_90():
    a = _with_ctf(
        astigmatism_um=torch.tensor(-0.04), astigmatism_angle_degrees=torch.tensor(10.0)
    )
    b = _with_ctf(
        astigmatism_um=torch.tensor(0.04), astigmatism_angle_degrees=torch.tensor(100.0)
    )
    point = torch.tensor([[100.0, 200.0, 300.0]])
    ctf_a = calculate_ctf_at_points(a, point, (48, 48), 3.0)
    ctf_b = calculate_ctf_at_points(b, point, (48, 48), 3.0)
    assert torch.allclose(ctf_a, ctf_b, atol=1e-4)


def test_ctf_at_points_gradients_are_finite():
    ts = _with_ctf(astigmatism_um=torch.zeros(3))  # zero: sqrt would give NaN
    names = [f.name for f in fields(ts.ctf) if getattr(ts.ctf, f.name) is not None]
    for name in names:
        getattr(ts.ctf, name).requires_grad_(True)
    points = torch.tensor([[100.0, 0.0, 500.0]], requires_grad=True)
    calculate_ctf_at_points(ts, points, (16, 16), 5.0).square().sum().backward()
    assert torch.isfinite(points.grad).all() and points.grad.abs().sum() > 0
    for name in names:
        assert torch.isfinite(getattr(ts.ctf, name).grad).all(), name


def test_ctf_follows_copy_and_to():
    ts = _with_ctf()
    copied = ts.copy()
    copied.ctf.defocus_um[0] = 0.0
    assert ts.ctf.defocus_um[0] == 3.0
    assert copied.ctf.voltage_kev == ts.ctf.voltage_kev
    ts.to("meta")  # tensors on "meta" have a device but no data
    assert all(
        getattr(ts.ctf, f.name).device.type == "meta"
        for f in fields(ts.ctf)
        if getattr(ts.ctf, f.name) is not None
    )
    assert _tilt_series().copy().ctf is None


def test_ctf_is_moved_to_the_tilt_series_device():
    ctf = replace(_ctf(), envelope_B=torch.tensor(50.0))
    ts = TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor(85.0),
        sample_translations=torch.zeros(3, 2),
        ctf=ctf,
        device="meta",
    )
    assert ts.ctf.defocus_um.device.type == "meta"
    assert ts.ctf.envelope_B.device.type == "meta"
    assert ctf.defocus_um.device.type == "cpu"


def test_missing_ctf_raises():
    with pytest.raises(ValueError, match="ctf"):
        calculate_defocus_at_points(_tilt_series(), torch.zeros(1, 3))
    with pytest.raises(ValueError, match="ctf"):
        calculate_ctf_at_points(_tilt_series(), torch.zeros(1, 3), (8, 8), 1.0)


def _exposures(defocus_um, **ctf_overrides):
    """One frameless exposure per tilt, each with a scalar CTF."""
    exposures = []
    for t, defocus in enumerate(defocus_um):
        ctf = _ctf(**ctf_overrides)
        per_tilt = {
            field.name: value if value.ndim == 0 else value[t]
            for field in fields(ctf)
            if (value := getattr(ctf, field.name)) is not None
        }
        per_tilt["defocus_um"] = torch.tensor(defocus)
        exposures.append(
            Exposure(
                pixel_spacing=1.0,
                n_frames=1,
                dose_per_frame=3.0,
                pre_exposure=3.0 * t,
                ctf=CTF(**per_tilt),
            )
        )
    return exposures


@pytest.mark.parametrize("stage2tomo", [None, STAGE2TOMO])
def test_ctf_from_exposures_has_the_fitted_defocus_at_each_image_centre(stage2tomo):
    """Away from the tilt axis an image centre sits above or below microscope
    z = 0, so the per-tilt defocus differs from the fitted one, but the
    defocus of the point at each image centre is the fitted one."""
    fitted = [3.0, 3.2, 3.4]
    ts = TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor([85.0, 85.0, 85.0]),
        sample_translations=torch.tensor(
            [[0.0, 0.0], [300.0, -500.0], [-800.0, 200.0]]
        ),
        x_tilts=5.0,
        stage2tomo=stage2tomo,
        exposures=_exposures(fitted),
    )
    centres = ts.image_centre_points()  # on the tomogram's plane z = 0
    assert torch.allclose(centres[:, 0], torch.zeros(3))
    projected = ts.project_points(centres)
    assert torch.allclose(
        projected.diagonal(dim1=0, dim2=1).T, torch.zeros(3, 2), atol=1e-2
    )
    defocus = calculate_defocus_at_points(ts, centres).diagonal()
    assert torch.allclose(defocus, torch.tensor(fitted), atol=1e-5)
    assert not torch.allclose(ts.ctf.defocus_um, torch.tensor(fitted), atol=1e-3)
    torch.testing.assert_close(ts.ctf.phase_shift_degrees, _ctf().phase_shift_degrees)


def test_ctf_from_exposures_is_the_fitted_ctf_for_centred_images():
    ts = TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor([85.0, 85.0, 85.0]),
        sample_translations=torch.zeros(3, 2),
        exposures=_exposures([3.0, 3.2, 3.4]),
    )
    torch.testing.assert_close(ts.ctf.defocus_um, torch.tensor([3.0, 3.2, 3.4]))
    assert ts.ctf.voltage_kev.shape == (3,)


def test_exposures_and_ctf():
    exposures = _exposures([3.0, 3.2, 3.4])
    ts = TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor(85.0),
        sample_translations=torch.zeros(3, 2),
        ctf=_ctf(defocus_um=torch.tensor(1.0)),
        exposures=exposures,
    )
    assert ts.ctf.defocus_um.shape == ()  # a given ctf is used as it is
    assert ts.copy().exposures == exposures
    # exposures without CTFs leave the ctf unset
    for exposure in exposures:
        exposure.ctf = None
    ts = TiltSeries(ANGLES, torch.tensor(85.0), torch.zeros(3, 2), exposures=exposures)
    assert ts.ctf is None
    with pytest.raises(ValueError, match="every exposure needs a CTF"):
        ts.ctf_from_exposures()
    with pytest.raises(ValueError, match="2 exposures for 3 tilts"):
        TiltSeries(
            ANGLES, torch.tensor(85.0), torch.zeros(3, 2), exposures=exposures[:2]
        )


def test_ctf_from_exposures_follows_the_geometry():
    """Built when read, the CTF follows refined alignments, also in a copy; a
    CTF that is set wins until it is set back to None."""
    ts = TiltSeries(
        tilt_angles=ANGLES,
        tilt_axis_angle=torch.tensor(85.0),
        sample_translations=torch.zeros(3, 2),
        exposures=_exposures([3.0, 3.2, 3.4]),
    )
    centred = ts.ctf.defocus_um
    ts.sample_translations = torch.tensor([[0.0, 0.0], [300.0, -500.0], [-800.0, 0.0]])
    torch.testing.assert_close(ts.ctf.defocus_um, ts.ctf_from_exposures().defocus_um)
    assert not torch.allclose(ts.ctf.defocus_um, centred, atol=1e-3)
    copy = ts.copy()
    copy.sample_translations = torch.zeros(3, 2)
    torch.testing.assert_close(copy.ctf.defocus_um, centred)
    ts.ctf = _ctf()
    torch.testing.assert_close(ts.ctf.defocus_um, _ctf().defocus_um)
    ts.ctf = None
    torch.testing.assert_close(ts.ctf.defocus_um, ts.ctf_from_exposures().defocus_um)


def test_fixed_ctf_keeps_the_defocus_when_the_centre_leaves_the_specimen():
    """Moving the reconstruction centre in z moves the plane a CTF from the
    exposures refers to, unless the CTF is fixed first."""
    ts = TiltSeries(
        torch.tensor([0.0, 60.0]),
        torch.tensor(85.0),
        torch.zeros(2, 2),
        exposures=_exposures([3.0, 3.2]),
    )
    fixed = ts.copy()
    fixed.ctf = fixed.ctf_from_exposures()
    centre = torch.zeros(1, 3)
    before = calculate_defocus_at_points(ts, centre)

    moved_centre = torch.tensor([[1000.0, 0.0, 0.0]])  # the same physical point
    for series in (ts, fixed):
        series.stage2tomo = series.stage2tomo.clone()
        series.stage2tomo[0, 3] = 1000.0
    torch.testing.assert_close(calculate_defocus_at_points(fixed, moved_centre), before)
    change = calculate_defocus_at_points(ts, moved_centre) - before
    torch.testing.assert_close(
        change.abs(), torch.tensor([[0.1, 0.2]]), atol=1e-4, rtol=0
    )


def _count_builds(monkeypatch):
    calls = []
    build = TiltSeries.ctf_from_exposures
    monkeypatch.setattr(
        TiltSeries, "ctf_from_exposures", lambda ts: calls.append(1) or build(ts)
    )
    return calls


def test_ctf_from_exposures_is_reused_until_an_input_changes(monkeypatch):
    """Building the CTF from the exposures costs a copy per field to the device,
    so it is reused, but any change of the geometry, of an exposure's CTF or of
    the returned CTF, in place or by replacement, builds it again."""
    build = TiltSeries.ctf_from_exposures
    calls = _count_builds(monkeypatch)
    exposures = _exposures([3.0, 3.2, 3.4])
    ts = TiltSeries(
        ANGLES, torch.tensor(85.0), torch.zeros(3, 2), exposures=exposures
    )  # builds it once to check that the exposures' CTFs combine
    first = ts.ctf
    assert ts.ctf is first
    calculate_ctf_at_points(ts, torch.zeros(2, 3), (8, 8), 1.0)
    assert len(calls) == 1

    changes = [
        lambda: ts.sample_translations.add_(torch.tensor([0.0, 100.0])),
        lambda: setattr(ts, "tilt_axis_angle", torch.tensor(80.0)),
        lambda: setattr(ts, "stage2tomo", STAGE2TOMO.clone()),
        lambda: ts.stage2tomo[0, 3].add_(50.0),
        lambda: exposures[1].ctf.defocus_um.add_(0.1),
        lambda: setattr(
            exposures[2],
            "ctf",
            replace(exposures[2].ctf, defocus_um=torch.tensor(3.6)),
        ),
        lambda: ts.ctf.defocus_um.add_(0.1),
    ]
    for n_builds, change in enumerate(changes, start=2):
        change()
        ctf = ts.ctf
        assert len(calls) == n_builds
        torch.testing.assert_close(ctf.defocus_um, build(ts).defocus_um)


@pytest.mark.parametrize("reason", ["gradients", "local_shifts"])
def test_ctf_from_exposures_is_built_on_every_read_when_it_cannot_be_reused(
    reason, monkeypatch
):
    """A local_shifts model can change unseen, and a graph cannot be
    backpropagated twice: then every read builds it."""
    ts = TiltSeries(
        ANGLES,
        torch.tensor(85.0),
        torch.tensor([[0.0, 0.0], [300.0, -500.0], [-800.0, 0.0]]),
        exposures=_exposures([3.0, 3.2, 3.4]),
    )
    if reason == "gradients":
        ts.sample_translations.requires_grad_(True)
    else:
        ts.local_shifts = lambda points: torch.zeros_like(points)
    calls = _count_builds(monkeypatch)
    for _ in range(2):
        defocus = ts.ctf.defocus_um
        if reason == "gradients":
            defocus.sum().backward()
            assert ts.sample_translations.grad.abs().sum() > 0
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"ctf": None}, "every exposure needs a CTF"),
        ({"ctf.envelope_B": torch.tensor(50.0)}, "envelope_B is set on only some"),
    ],
)
def test_exposure_ctfs_that_do_not_combine_raise(change, match):
    exposures = _exposures([3.0, 3.2, 3.4])
    [(key, value)] = change.items()
    if key == "ctf":
        exposures[1].ctf = value
    else:
        exposures[1].ctf = replace(exposures[1].ctf, envelope_B=value)
    with pytest.raises(ValueError, match=match):
        TiltSeries(ANGLES, torch.tensor(85.0), torch.zeros(3, 2), exposures=exposures)
