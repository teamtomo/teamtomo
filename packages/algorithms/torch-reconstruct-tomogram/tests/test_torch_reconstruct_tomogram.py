import numpy as np
import pytest
import torch
from torch_affine_utils.transforms_3d import Rz
from torch_fourier_slice import gridding_correction
from torch_tilt_series import TiltSeries, load_tilt_series_images

import torch_reconstruct_tomogram
from torch_reconstruct_tomogram import (
    project_points,
    reconstruct_subvolume,
    reconstruct_tomogram,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make_tilt_series(tmp_path, device="cpu", size=32):
    mrcfile = pytest.importorskip("mrcfile")
    tilt_angles = torch.tensor([-30.0, 0.0, 30.0])
    images = np.zeros((3, size, size), dtype=np.float32)
    c = size // 2
    images[:, c - 2 : c + 2, c - 2 : c + 2] = 1.0
    image_path = tmp_path / "images.mrc"
    mrcfile.write(image_path, images, overwrite=True)
    return TiltSeries(
        tilt_angles=tilt_angles,
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((3, 2)),
        image_path=image_path,
        pixel_spacing=1.0,
        device=device,
    )


def test_imports_with_version():
    assert isinstance(torch_reconstruct_tomogram.__version__, str)


@pytest.mark.parametrize("device", DEVICES)
def test_reconstruct_subvolume(device, tmp_path):
    tilt_series = make_tilt_series(tmp_path, device)
    point_zyx = torch.tensor([0.0, 0.0, 0.0], device=device)
    subvolume = reconstruct_subvolume(tilt_series, point_zyx, sidelength=8)
    assert subvolume.shape == (8, 8, 8)
    assert subvolume.dtype == torch.float32
    assert device in str(subvolume.device)
    assert torch.isfinite(subvolume).all()


@pytest.mark.parametrize("device", DEVICES)
def test_reconstruct_subvolume_rank_polymorphic(device, tmp_path):
    tilt_series = make_tilt_series(tmp_path, device)

    # single point (3,) -> (d, h, w)
    point = torch.tensor([0.0, 0.0, 0.0], device=device)
    assert reconstruct_subvolume(tilt_series, point, sidelength=8).shape == (8, 8, 8)

    # batch (N, 3) -> (N, d, h, w)
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], device=device)
    assert reconstruct_subvolume(tilt_series, points, sidelength=8).shape == (
        2,
        8,
        8,
        8,
    )

    # 2D grid (a, b, 3) -> (a, b, d, h, w)
    grid_2d = torch.zeros(2, 3, 3, device=device)
    assert reconstruct_subvolume(tilt_series, grid_2d, sidelength=8).shape == (
        2,
        3,
        8,
        8,
        8,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_reconstruct_subvolume_output_pixel_spacing(device, tmp_path):
    tilt_series = make_tilt_series(tmp_path, device)
    point = torch.tensor([0.0, 0.0, 0.0], device=device)

    subvolume_default = reconstruct_subvolume(tilt_series, point, sidelength=8)
    subvolume_explicit = reconstruct_subvolume(
        tilt_series, point, sidelength=8, output_pixel_spacing=1.0
    )
    assert torch.allclose(subvolume_default, subvolume_explicit)

    subvolume_coarse = reconstruct_subvolume(
        tilt_series, point, sidelength=8, output_pixel_spacing=2.0
    )
    assert subvolume_coarse.shape == (8, 8, 8)
    assert torch.isfinite(subvolume_coarse).all()


@pytest.mark.parametrize("device", DEVICES)
def test_reconstruct_subvolume_local_shifts(device, tmp_path):
    tilt_series = make_tilt_series(tmp_path, device)
    point = torch.tensor([0.0, 0.0, 0.0], device=device)

    def zero_local_shifts(projected_yx):
        return torch.zeros_like(projected_yx)

    subvolume_default = reconstruct_subvolume(tilt_series, point, sidelength=8)
    tilt_series.local_shifts_2d = zero_local_shifts
    subvolume_with_hook = reconstruct_subvolume(tilt_series, point, sidelength=8)
    assert torch.allclose(subvolume_default, subvolume_with_hook)


def test_project_points_local_shifts_are_angstroms_not_pixels():
    # pixel_spacing != 1 so an Angstrom-space shift and a pixel-space shift
    # would disagree if local_shifts were (still) being applied in pixels.
    shift_ang = torch.tensor([5.0, -3.0])

    def shift_fn(projected_yx_ang):
        return shift_ang.expand_as(projected_yx_ang)

    tilt_series_shifted = TiltSeries(
        tilt_angles=torch.tensor([0.0]),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((1, 2)),
        pixel_spacing=2.0,
        local_shifts_2d=shift_fn,
    )
    tilt_series = TiltSeries(
        tilt_angles=torch.tensor([0.0]),
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((1, 2)),
        pixel_spacing=2.0,
    )
    point = torch.tensor([[0.0, 0.0, 0.0]])

    shifted_px = project_points(tilt_series_shifted, point)
    unshifted_px = project_points(tilt_series, point)
    # shift is applied in Angstroms, then the whole result is divided by
    # pixel_spacing so the pixel-space delta is shift_ang / pixel_spacing,
    # not shift_ang itself.
    expected_delta_px = shift_ang / tilt_series.pixel_spacing
    assert torch.allclose(
        (shifted_px - unshifted_px)[0, 0], expected_delta_px, atol=1e-5
    )


@pytest.mark.parametrize("source", ["disk", "preloaded"])
@pytest.mark.parametrize("device", DEVICES)
def test_reconstruct_subvolume_preprocess_toggle(source, device, tmp_path):
    # with preloaded images `preprocess` still applies: `images` replaces the
    # loading step only, which lets two half-stacks be preprocessed identically
    tilt_series = make_tilt_series(tmp_path, device)
    point = torch.tensor([0.0, 0.0, 0.0], device=device)
    images = load_tilt_series_images(tilt_series) if source == "preloaded" else None

    preprocessed = reconstruct_subvolume(
        tilt_series, point, sidelength=8, images=images, preprocess=True
    )
    raw = reconstruct_subvolume(
        tilt_series, point, sidelength=8, images=images, preprocess=False
    )
    assert not torch.allclose(preprocessed, raw)


@pytest.mark.parametrize(
    ("volume_shape", "output_pixel_spacing"),
    [
        ((16, 16, 16), None),
        ((8, 24, 20), None),  # not divisible by sidelength: cropped to the shape
        ((16, 16, 16), 2.0),
    ],
)
@pytest.mark.parametrize("device", DEVICES)
def test_reconstruct_tomogram(volume_shape, output_pixel_spacing, device, tmp_path):
    tilt_series = make_tilt_series(tmp_path, device)
    volume = reconstruct_tomogram(
        tilt_series,
        volume_shape,
        sidelength=8,
        output_pixel_spacing=output_pixel_spacing,
    )
    assert volume.shape == volume_shape
    assert volume.dtype == torch.float32
    assert device in str(volume.device)
    assert torch.isfinite(volume).all()


@pytest.mark.parametrize("device", DEVICES)
def test_reconstruct_tomogram_batch_size(device, tmp_path):
    tilt_series = make_tilt_series(tmp_path, device)
    recon_no_batch = reconstruct_tomogram(tilt_series, (16, 16, 16), sidelength=8)
    recon_with_batch = reconstruct_tomogram(
        tilt_series, (16, 16, 16), sidelength=8, batch_size=2
    )
    assert recon_no_batch.shape == (16, 16, 16)
    assert recon_with_batch.shape == (16, 16, 16)
    # to float32 precision at the volume's scale: the insertion adds its samples
    # with atomics (the Mojo kernels, and torch's index_add_ on CUDA), so their
    # order, and the rounding, vary between calls even without batching
    diff = torch.abs(recon_no_batch - recon_with_batch.to(recon_no_batch.device)).max()
    assert diff <= 1e-6 * recon_no_batch.abs().max()


def _scaled_sheared_rz(angle):
    m = Rz(torch.tensor(angle), device="cpu")
    shear_scale = torch.eye(4)
    shear_scale[1, 2] = 0.2  # y += 0.2 x
    shear_scale[0, 0] = 1.1  # z scaled
    return shear_scale @ m


@pytest.mark.parametrize("levelled2tomo", ["rotation", "rotation_scale_shear"])
def test_reconstruct_subvolume_rotation_includes_tomo2sample(
    levelled2tomo, tmp_path, monkeypatch
):
    """The Fourier-insertion rotation must be the tomogram -> detector
    rotation (projection_matrices' rotation composed with tomo2sample's),
    not just projection_matrices' sample -> detector rotation alone.
    Otherwise every patch is reconstructed oriented to sample space while
    being tiled into an axis-aligned tomogram-space grid, tearing apart at
    patch boundaries whenever sample2tomo carries a rotation. No-op when
    sample2tomo is the default identity, which is why this needs its own
    explicit test rather than relying on the (identity-only) tests above.
    """
    import torch_reconstruct_tomogram.reconstruct as reconstruct_module

    tilt_series = make_tilt_series(tmp_path)
    if levelled2tomo == "rotation":
        tilt_series.levelled2tomo = Rz(torch.tensor(37.0), device="cpu")
    else:  # levelled2tomo is an arbitrary transform, not only a rotation
        tilt_series.levelled2tomo = _scaled_sheared_rz(37.0)

    captured = {}
    real_insert = reconstruct_module.insert_central_slices_rfft_3d_multichannel

    def spy(*args, **kwargs):
        captured["rotation_matrices"] = kwargs["rotation_matrices"].clone()
        return real_insert(*args, **kwargs)

    monkeypatch.setattr(
        reconstruct_module, "insert_central_slices_rfft_3d_multichannel", spy
    )

    reconstruct_subvolume(tilt_series, torch.tensor([0.0, 0.0, 0.0]), sidelength=8)

    expected_forward = (
        tilt_series.projection_matrices[:, :3, :3] @ tilt_series.tomo2sample[:3, :3]
    )
    # Fourier slice theorem: detector frequency k lies at volume frequency
    # L^T k for d = L p (for a pure rotation, L^T = L^-1)
    assert torch.allclose(captured["rotation_matrices"], expected_forward.mT, atol=1e-6)
    if levelled2tomo == "rotation":
        expected_inverse = torch.linalg.inv(expected_forward)
        assert torch.allclose(
            captured["rotation_matrices"], expected_inverse, atol=1e-5
        )


def test_reconstruct_subvolume_clamps_insertion_weights(tmp_path, monkeypatch):
    """A frequency inserted with total weight w < 1 keeps that fraction of its
    value: the weights are clamped to 1 before dividing, as in
    torch-fourier-slice's backproject. Dividing by w itself would amplify
    sparsely sampled frequencies into noise."""
    import torch_reconstruct_tomogram.reconstruct as reconstruct_module

    real_insert = reconstruct_module.insert_central_slices_rfft_3d_multichannel

    def reconstruct_with_weight(weight):
        def uniform(*args, **kwargs):
            volume_rfft, weights = real_insert(*args, **kwargs)
            return torch.full_like(volume_rfft, weight), torch.full_like(
                weights, weight
            )

        monkeypatch.setattr(
            reconstruct_module, "insert_central_slices_rfft_3d_multichannel", uniform
        )
        return reconstruct_subvolume(
            tilt_series, torch.zeros(3), sidelength=8, preprocess=False
        )

    tilt_series = make_tilt_series(tmp_path)
    fully_sampled = reconstruct_with_weight(1.0)
    sparsely_sampled = reconstruct_with_weight(0.25)
    assert torch.allclose(sparsely_sampled, 0.25 * fully_sampled, atol=1e-6)


@pytest.mark.parametrize("function", ["subvolume", "tomogram"])
@pytest.mark.parametrize("device", DEVICES)
def test_preloaded_images_equal_images_from_disk(function, device, tmp_path):
    tilt_series = make_tilt_series(tmp_path, device)
    if function == "subvolume":
        point = torch.tensor([0.0, 0.0, 0.0], device=device)

        def reconstruct(**kwargs):
            return reconstruct_subvolume(tilt_series, point, sidelength=8, **kwargs)
    else:

        def reconstruct(**kwargs):
            return reconstruct_tomogram(
                tilt_series, (16, 16, 16), sidelength=8, **kwargs
            )

    from_disk = reconstruct()
    preloaded = reconstruct(images=load_tilt_series_images(tilt_series))
    assert torch.allclose(from_disk, preloaded)


@pytest.mark.parametrize(
    ("edge_taper", "output_pixel_spacing", "width"),
    [(16, None, 16), (8, 2.0, 16), (0, None, 0)],  # width in input pixels
)
@pytest.mark.parametrize("function", ["subvolume", "tomogram"])
def test_edge_taper_fades_image_borders_in_output_voxels(
    function, edge_taper, output_pixel_spacing, width, tmp_path, monkeypatch
):
    import torch_reconstruct_tomogram.reconstruct as reconstruct_module

    captured = {}
    real_extract = reconstruct_module._extract_particle_tilt_series

    def spy(tilt_series, images, *args, **kwargs):
        captured["images"] = images.clone()
        return real_extract(tilt_series, images, *args, **kwargs)

    monkeypatch.setattr(reconstruct_module, "_extract_particle_tilt_series", spy)
    tilt_series = make_tilt_series(tmp_path, size=64)
    generator = torch.Generator().manual_seed(0)
    images = 5 + torch.randn((3, 64, 64), generator=generator)
    kwargs = {
        "images": images,
        "preprocess": False,  # the taper applies with or without preprocessing
        "edge_taper": edge_taper,
        "output_pixel_spacing": output_pixel_spacing,
    }
    if function == "subvolume":
        reconstruct_subvolume(tilt_series, torch.zeros(3), sidelength=8, **kwargs)
    else:
        reconstruct_tomogram(tilt_series, (16, 16, 16), sidelength=8, **kwargs)

    tapered = captured["images"]
    if width == 0:
        assert torch.equal(tapered, images)
        return
    mean = images.mean(dim=(-2, -1), keepdim=True)
    # the outermost pixels sit at the image mean, the interior is untouched
    assert (tapered[:, :, 0] - mean[..., 0]).abs().max() < 0.05
    assert (tapered[:, 0, :] - mean[..., 0]).abs().max() < 0.05
    inner = (slice(None), slice(width, -width), slice(width, -width))
    assert torch.equal(tapered[inner], images[inner])
    # ... and the taper reaches exactly `width` pixels in
    edge_band = tapered[:, width - 1, width:-width] - images[:, width - 1, width:-width]
    assert edge_band.abs().max() > 0


def test_preloaded_images_must_match_tilt_series_geometry(tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    point = torch.tensor([0.0, 0.0, 0.0])
    # geometry describes 3 tilts, so a 2-image stack is a caller error
    too_few = torch.zeros((2, 32, 32))
    with pytest.raises(ValueError, match="2 tilts but tilt_series geometry"):
        reconstruct_subvolume(tilt_series, point, sidelength=8, images=too_few)


@pytest.mark.parametrize("device", DEVICES)
def test_two_image_stacks_share_one_tilt_series_alignment(device, tmp_path):
    # the motivating case: even/odd halves of a dose-fractionated movie are
    # reconstructed through one shared alignment, and neither half is on disk
    tilt_series = make_tilt_series(tmp_path, device)
    images = load_tilt_series_images(tilt_series)
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(images.shape, generator=generator).to(images.device)

    half_a = reconstruct_tomogram(
        tilt_series, (16, 16, 16), sidelength=8, images=images + noise
    )
    half_b = reconstruct_tomogram(
        tilt_series, (16, 16, 16), sidelength=8, images=images - noise
    )
    assert half_a.shape == (16, 16, 16)
    assert half_b.shape == (16, 16, 16)
    assert not torch.allclose(half_a, half_b)


def _delta_images(tilt_series, size):
    """One bright pixel at the image centre [size // 2] of every tilt."""
    images = torch.zeros((len(tilt_series.tilt_angles), size, size))
    images[:, size // 2, size // 2] = 1.0
    return images


def _argmax_zyx(volume):
    return np.unravel_index(int(volume.argmax()), volume.shape)


@pytest.mark.parametrize("sidelength", [8, 9])
def test_reconstruct_subvolume_odd_sidelength_shape_and_centre(sidelength, tmp_path):
    tilt_series = make_tilt_series(tmp_path, size=48)
    subvolume = reconstruct_subvolume(
        tilt_series,
        torch.zeros(3),
        sidelength=sidelength,
        images=_delta_images(tilt_series, 48),
        preprocess=False,
    )
    assert subvolume.shape == (sidelength,) * 3
    assert _argmax_zyx(subvolume) == (sidelength // 2,) * 3


def test_reconstruct_subvolume_odd_native_crop_size_stays_centred(tmp_path):
    # 2 * 24 * (48 / 47) rounds to an odd native crop size of 49 pixels
    tilt_series = make_tilt_series(tmp_path, size=96)
    subvolume = reconstruct_subvolume(
        tilt_series,
        torch.zeros(3),
        sidelength=24,
        output_pixel_spacing=48 / 47,
        images=_delta_images(tilt_series, 96),
        preprocess=False,
    )
    assert _argmax_zyx(subvolume) == (12, 12, 12)


@pytest.mark.parametrize("sidelength", [8, 9])
def test_reconstruct_tomogram_odd_sidelength_keeps_position(sidelength, tmp_path):
    tilt_series = make_tilt_series(tmp_path, size=48)
    volume = reconstruct_tomogram(
        tilt_series,
        (32, 32, 32),
        sidelength=sidelength,
        images=_delta_images(tilt_series, 48),
        preprocess=False,
    )
    assert volume.shape == (32, 32, 32)
    assert _argmax_zyx(volume) == (16, 16, 16)


def _spy_on_preprocessing(monkeypatch):
    import torch_reconstruct_tomogram.reconstruct as module

    calls = []
    original = module.preprocess_tilt_series_images

    def spy(images, **kwargs):
        calls.append(kwargs)
        return original(images, **kwargs)

    monkeypatch.setattr(module, "preprocess_tilt_series_images", spy)
    return calls


def test_preprocessing_defaults_and_kwargs(tmp_path, monkeypatch):
    calls = _spy_on_preprocessing(monkeypatch)
    tilt_series = make_tilt_series(tmp_path)
    # no kwargs: preprocess_tilt_series_images' own defaults (low=0: the mean)
    reconstruct_tomogram(tilt_series, (16, 16, 16), sidelength=8)
    reconstruct_subvolume(tilt_series, torch.zeros(3), sidelength=8)
    # kwargs are forwarded as given
    reconstruct_tomogram(tilt_series, (16, 16, 16), sidelength=8, low=0.1)
    reconstruct_subvolume(
        tilt_series, torch.zeros(3), sidelength=8, high=0.3, bandpass_padding=4
    )
    # no preprocessing: not called
    reconstruct_tomogram(tilt_series, (16, 16, 16), sidelength=8, preprocess=False)
    assert calls == [{}, {}, {"low": 0.1}, {"high": 0.3, "bandpass_padding": 4}]


@pytest.mark.parametrize("device", DEVICES)
def test_gridding_correction_divides_by_sinc2(device, tmp_path):
    """On by default; the corrected result is the uncorrected one over sinc^2."""
    tilt_series = make_tilt_series(tmp_path, device)
    point = torch.zeros(3, device=device)
    corrected = reconstruct_subvolume(tilt_series, point, sidelength=8)
    uncorrected = reconstruct_subvolume(
        tilt_series, point, sidelength=8, gridding_correction=False
    )
    sinc2 = gridding_correction(16, "linear", device=device, crop=8)
    assert not torch.allclose(corrected, uncorrected)
    torch.testing.assert_close(corrected, uncorrected / sinc2)


def test_reconstruct_tomogram_forwards_gridding_correction(tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    kwargs = {"volume_shape": (8, 8, 8), "sidelength": 8}
    corrected = reconstruct_tomogram(tilt_series, **kwargs)
    uncorrected = reconstruct_tomogram(tilt_series, gridding_correction=False, **kwargs)
    assert not torch.allclose(corrected, uncorrected)


def _point_peaks(tilt_series, points, size=128, sidelength=64):
    """Reconstruct Gaussian blobs at the projections of `points`; their peaks."""
    projected = tilt_series.project_points(points) + size // 2  # pixels
    grid = torch.stack(
        torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij"), dim=-1
    ).float()  # (size, size, yx)
    # (n_tilts, size, size): sum over points of exp(-|pixel - position|^2 / 2)
    offsets = grid[None, None] - projected.transpose(0, 1)[:, :, None, None]
    images = torch.exp(-0.5 * (offsets**2).sum(-1)).sum(dim=1)
    volume = reconstruct_subvolume(
        tilt_series, torch.zeros(3), sidelength, images=images, preprocess=False
    )
    index = torch.round(points).long() + sidelength // 2
    return volume[index[:, 0], index[:, 1], index[:, 2]]


@pytest.mark.parametrize("geometry", ["scales", "sheared_levelled2tomo"])
def test_reconstruction_follows_non_rotation_geometry(geometry):
    """Points away from the subvolume center come out as sharp as with a pure
    rotation when the projection also scales (per-tilt scales) or shears
    (levelled2tomo): the insertion uses the projection's transpose."""
    tilt_angles = torch.arange(-60.0, 61.0, 5.0)
    g = torch.Generator().manual_seed(0)
    points = (torch.rand(30, 3, generator=g) - 0.5) * torch.tensor([16.0, 44.0, 44.0])
    points = points[points[:, 1:].norm(dim=-1) > 12]  # away from the center
    rotation_only = TiltSeries(
        tilt_angles=tilt_angles,
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros(len(tilt_angles), 2),
        pixel_spacing=1.0,
    )
    other = rotation_only.copy()
    if geometry == "scales":
        other.scales = 1 + 0.05 * (tilt_angles / 60) ** 2
    else:
        shear = torch.eye(4)
        shear[1, 2] = 0.1
        other.levelled2tomo = shear @ Rz(torch.tensor(20.0))
    baseline = _point_peaks(rotation_only, points).mean()
    assert _point_peaks(other, points).mean() > 0.9 * baseline
