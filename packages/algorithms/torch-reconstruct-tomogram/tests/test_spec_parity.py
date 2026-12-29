"""The package against the straightforward pipeline in `_spec`, case by case.

The expected values are the spec's, on the CPU with torch-fourier-slice on its
plain-torch backend. The package, on every device and torch-fourier-slice
backend, must give its values (and gradients) to float32 rounding. The cases
are one matrix shared by the subvolume, tomogram and gradient checks: add a
case here (and the behaviour to `_spec`) when the package grows an option.
"""

from __future__ import annotations

import _spec
import pytest
import torch
import torch_fourier_slice as tfs
from torch_affine_utils.transforms_3d import Rz
from torch_cryo_image_models import TiltSeries
from torch_ctf import CTF

import torch_reconstruct_tomogram as trt
from torch_reconstruct_tomogram import reconstruct

# torch's own MPS warnings, raised by the spec as much as by the package:
# irfftn/ifft resize their output on MPS, and fourier_rescale's 4D constant pad
# is emulated
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:An output with one or more elements was resized"
    ),
    pytest.mark.filterwarnings("ignore:MPS. The constant padding of more than 3"),
]

DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="no MPS device"
        ),
    ),
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device"
        ),
    ),
]


TFS_REFERENCE = "reference"  # torch-fourier-slice's plain-torch backend
# the torch-fourier-slice backends under the package
TFS_BACKENDS = [TFS_REFERENCE, "auto"]

# relative to the largest voxel of the spec's volume
RTOL = 1e-4

CASES = {
    "even": {"sidelength": 16},
    "odd": {"sidelength": 15},
    "rescaled": {"sidelength": 16, "output_pixel_spacing": 13.0},
    "rescaled-odd-native": {"sidelength": 12, "output_pixel_spacing": 7.3},
    "stage2tomo": {"sidelength": 16, "stage2tomo_deg": 37.0},
    "local-shifts": {"sidelength": 16, "local_shifts": True},
    "no-edge-taper": {"sidelength": 16, "edge_taper": 0},
    "no-gridding-correction": {"sidelength": 16, "gridding_correction": False},
    "equal-tilts": {"sidelength": 16, "cos_tilt_weighting": False, "weight_floor": 1.0},
    "ctf": {"sidelength": 16, "ctf_weighting": True},
    "ctf-odd-stage2tomo": {
        "sidelength": 15,
        "stage2tomo_deg": 37.0,
        "ctf_weighting": True,
    },
    "ctf-rescaled": {
        "sidelength": 16,
        "output_pixel_spacing": 13.0,
        "ctf_weighting": True,
    },
}


def make_case(case: dict, device: str = "cpu", seed: int = 0):
    """Tilt series, images and patch centres (some off the images) of a case."""
    g = torch.Generator().manual_seed(seed)
    n_tilts = 7
    local = None
    if case.get("local_shifts"):

        def local(points_ang):  # smooth sample-space deformation, Angstroms
            return 5.0 * torch.sin(points_ang / 300.0)

    ts = TiltSeries(
        tilt_angles=torch.linspace(-60, 60, n_tilts),
        tilt_axis_angle=torch.tensor(85.0),
        sample_translations=torch.randn(n_tilts, 2, generator=g) * 15,
        stage2tomo=(
            Rz(torch.tensor(case["stage2tomo_deg"]))
            if "stage2tomo_deg" in case
            else None
        ),
        local_shifts=local,
        pixel_spacing=10.0,
        ctf=CTF(  # only read with ctf_weighting
            defocus_um=torch.linspace(2.0, 4.0, n_tilts),
            astigmatism_um=0.3,
            astigmatism_angle_degrees=25.0,
            voltage_kev=300.0,
            spherical_aberration_mm=2.7,
            amplitude_contrast_fraction=0.07,
            phase_shift_degrees=0.0,
        ),
        device=device,
    )
    # not zero-mean: the edge taper fades to the mean, not to zero
    images = (0.5 + torch.randn(n_tilts, 72, 88, generator=g)).to(device)
    points = (torch.rand(2, 3, 3, generator=g) - 0.5) * torch.tensor(
        [400.0, 1000.0, 1200.0]
    )  # (2, 3) batch shape; the corners lie off the images
    return ts, images, points.to(device)


def ground_truth_subvolume(case):
    ts, images, points = make_case(case)
    with tfs.use_backend(TFS_REFERENCE):
        return _spec.reconstruct_subvolume(
            ts,
            images,
            points,
            case["sidelength"],
            output_pixel_spacing=case.get("output_pixel_spacing"),
            edge_taper=case.get("edge_taper", 16),
            gridding_correction=case.get("gridding_correction", True),
            cos_tilt_weighting=case.get("cos_tilt_weighting", True),
            weight_floor=case.get("weight_floor", 2.0),
            ctf_weighting=case.get("ctf_weighting", False),
        )


def assert_close(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    scale = expected.abs().max()
    err = (actual.detach().cpu() - expected.detach().cpu()).abs().max()
    assert err <= RTOL * scale, f"max error {err:.3g} vs scale {scale:.3g}"


@pytest.mark.parametrize("tfs_backend", TFS_BACKENDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case_name", list(CASES))
def test_subvolume_matches_spec(case_name, device, tfs_backend):
    case = CASES[case_name]
    expected = ground_truth_subvolume(case)
    ts, images, points = make_case(case, device)
    with tfs.use_backend(tfs_backend):
        actual = trt.reconstruct_subvolume(
            ts,
            points,
            case["sidelength"],
            output_pixel_spacing=case.get("output_pixel_spacing"),
            edge_taper=case.get("edge_taper", 16),
            gridding_correction=case.get("gridding_correction", True),
            cos_tilt_weighting=case.get("cos_tilt_weighting", True),
            weight_floor=case.get("weight_floor", 2.0),
            ctf_weighting=case.get("ctf_weighting", False),
            images=images,
            preprocess=False,
        )
    assert actual.device.type == device
    assert_close(actual, expected)


TOMOGRAM_CASES = {
    "even": {"volume_shape": (20, 48, 56), "sidelength": 16},
    "odd": {"volume_shape": (21, 47, 50), "sidelength": 15, "blend_margin": 3},
    "rescaled": {
        "volume_shape": (16, 40, 40),
        "sidelength": 16,
        "output_pixel_spacing": 13.0,
    },
    "no-edge-taper": {
        "volume_shape": (20, 48, 56),
        "sidelength": 16,
        "edge_taper": 0,
    },
    "no-gridding-correction": {
        "volume_shape": (20, 48, 56),
        "sidelength": 16,
        "gridding_correction": False,
    },
    "equal-tilts": {
        "volume_shape": (20, 48, 56),
        "sidelength": 16,
        "cos_tilt_weighting": False,
        "weight_floor": 1.0,
    },
    "ctf-chunked": {
        "volume_shape": (20, 48, 56),
        "sidelength": 16,
        "ctf_weighting": True,
        "max_memory_gb": 5 * 16 * 48**2 * 25 / 1024**3,
    },
    # a budget of ~5 patches of 16 + 2 * 4 voxels, so they are done in chunks
    "chunked": {
        "volume_shape": (20, 48, 56),
        "sidelength": 16,
        "max_memory_gb": 5 * 16 * 48**2 * 25 / 1024**3,
    },
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case_name", list(TOMOGRAM_CASES))
def test_tomogram_matches_spec(case_name, device):
    case = dict(TOMOGRAM_CASES[case_name])
    max_memory_gb = case.pop("max_memory_gb", None)
    ts, images, _ = make_case({}, "cpu")
    with tfs.use_backend(TFS_REFERENCE):
        expected = _spec.reconstruct_tomogram(ts, images, **case)
    ts, images, _ = make_case({}, device)
    if max_memory_gb is not None:
        case["max_memory_gb"] = max_memory_gb
    actual = trt.reconstruct_tomogram(ts, images=images, preprocess=False, **case)
    assert actual.device.type == device
    assert_close(actual, expected)


@pytest.mark.parametrize("tfs_backend", TFS_BACKENDS)
@pytest.mark.parametrize(
    "case_name", ["even", "odd", "rescaled", "ctf", "ctf-rescaled"]
)
def test_image_gradients_match_spec(case_name, tfs_backend):
    """d(loss)/d(images) agrees: the package is differentiable like the spec."""
    case = CASES[case_name]
    grads = []
    for run in ("spec", "package"):
        ts, images, points = make_case(case)
        images.requires_grad_(True)
        if run == "spec":
            with tfs.use_backend(TFS_REFERENCE):
                out = _spec.reconstruct_subvolume(
                    ts,
                    images,
                    points,
                    case["sidelength"],
                    output_pixel_spacing=case.get("output_pixel_spacing"),
                    edge_taper=case.get("edge_taper", 16),
                    gridding_correction=case.get("gridding_correction", True),
                    cos_tilt_weighting=case.get("cos_tilt_weighting", True),
                    weight_floor=case.get("weight_floor", 2.0),
                    ctf_weighting=case.get("ctf_weighting", False),
                )
        else:
            with tfs.use_backend(tfs_backend):
                out = trt.reconstruct_subvolume(
                    ts,
                    points,
                    case["sidelength"],
                    output_pixel_spacing=case.get("output_pixel_spacing"),
                    edge_taper=case.get("edge_taper", 16),
                    gridding_correction=case.get("gridding_correction", True),
                    cos_tilt_weighting=case.get("cos_tilt_weighting", True),
                    weight_floor=case.get("weight_floor", 2.0),
                    ctf_weighting=case.get("ctf_weighting", False),
                    images=images,
                    preprocess=False,
                )
        g = torch.Generator().manual_seed(1)
        (out * torch.randn(out.shape, generator=g)).sum().backward()
        grads.append(images.grad)
    assert_close(grads[1], grads[0])


def test_subvolumes_are_chunked_to_max_memory(monkeypatch):
    calls = []
    real = reconstruct._reconstruct_patches

    def spy(tilt_series, prepared, points_zyx, *args):
        calls.append(len(points_zyx))
        return real(tilt_series, prepared, points_zyx, *args)

    monkeypatch.setattr(reconstruct, "_reconstruct_patches", spy)
    ts, images, points = make_case(CASES["even"])  # 6 points, 32^3 boxes
    one_patch_gb = 16 * 32 * 32 * 17 / 1024**3
    out = trt.reconstruct_subvolume(
        ts,
        points,
        16,
        images=images,
        preprocess=False,
        max_memory_gb=2.5 * one_patch_gb,
    )
    assert calls == [2, 2, 2]
    torch.testing.assert_close(
        out,
        trt.reconstruct_subvolume(ts, points, 16, images=images, preprocess=False),
        rtol=0,
        atol=1e-6 * out.abs().max().item(),
    )
    with pytest.raises(ValueError, match="max_memory_gb must be positive"):
        trt.reconstruct_subvolume(ts, points, 16, images=images, max_memory_gb=0)


def test_pruned_irfftn_crop_is_the_centred_crop():
    for n, s in ((16, 8), (16, 7), (15, 6), (12, 12)):
        x = torch.fft.rfftn(torch.randn(2, n, n, n), dim=(-3, -2, -1))
        x.requires_grad_(True)
        full = torch.fft.fftshift(
            torch.fft.irfftn(x, s=(n,) * 3, dim=(-3, -2, -1)), dim=(-3, -2, -1)
        )
        lo = n // 2 - s // 2
        expected = full[..., lo : lo + s, lo : lo + s, lo : lo + s]
        pruned = reconstruct._pruned_irfftn_crop(x, n, s)
        torch.testing.assert_close(pruned, expected)
        cotangent = torch.randn_like(expected)
        [grad] = torch.autograd.grad(pruned, x, cotangent)
        [expected_grad] = torch.autograd.grad(expected, x, cotangent)
        torch.testing.assert_close(grad, expected_grad)
