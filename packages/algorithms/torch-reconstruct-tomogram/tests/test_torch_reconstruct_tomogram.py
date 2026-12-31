import numpy as np
import pytest
import torch
from torch_affine_utils.transforms_3d import Rz
from torch_fourier_slice import gridding_correction
from torch_tilt_series import TiltSeries, load_tilt_series_images

from torch_reconstruct_tomogram import (
    project_points,
    reconstruct_subvolume,
    reconstruct_tomogram,
)


def make_tilt_series(tmp_path, size=32):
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
    )


def test_reconstruct_subvolume_rank_polymorphic(tmp_path):
    tilt_series = make_tilt_series(tmp_path)

    # single point (3,) -> (d, h, w)
    point = torch.tensor([0.0, 0.0, 0.0])
    assert reconstruct_subvolume(tilt_series, point, sidelength=8).shape == (8, 8, 8)

    # batch (N, 3) -> (N, d, h, w)
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert reconstruct_subvolume(tilt_series, points, sidelength=8).shape == (
        2,
        8,
        8,
        8,
    )

    # 2D grid (a, b, 3) -> (a, b, d, h, w)
    grid_2d = torch.zeros(2, 3, 3)
    assert reconstruct_subvolume(tilt_series, grid_2d, sidelength=8).shape == (
        2,
        3,
        8,
        8,
        8,
    )


def test_reconstruct_subvolume_output_pixel_spacing(tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    point = torch.tensor([0.0, 0.0, 0.0])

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


def test_reconstruct_subvolume_local_shifts(tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    point = torch.tensor([0.0, 0.0, 0.0])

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


def test_reconstruct_subvolume_preprocess_toggle(tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    point = torch.tensor([0.0, 0.0, 0.0])
    preprocessed = reconstruct_subvolume(tilt_series, point, sidelength=8)
    raw = reconstruct_subvolume(tilt_series, point, sidelength=8, preprocess=False)
    assert not torch.allclose(preprocessed, raw)


def test_reconstruct_tomogram(tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    volume_shape = (8, 24, 20)  # not divisible by sidelength: cropped to the shape
    volume = reconstruct_tomogram(
        tilt_series, volume_shape, sidelength=8, output_pixel_spacing=2.0
    )
    assert volume.shape == volume_shape
    assert volume.dtype == torch.float32
    assert torch.isfinite(volume).all()


def test_reconstruct_tomogram_max_memory_gb(tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    recon_no_batch = reconstruct_tomogram(tilt_series, (16, 16, 16), sidelength=8)
    # two 24^3 boxes' working memory: the 8 patches are done 2 at a time
    recon_with_batch = reconstruct_tomogram(
        tilt_series,
        (16, 16, 16),
        sidelength=8,
        max_memory_gb=2 * 16 * 24**2 * 13 / 1024**3,
    )
    assert recon_no_batch.shape == (16, 16, 16)
    assert recon_with_batch.shape == (16, 16, 16)
    # to float32 precision at the volume's scale: the insertion adds its samples
    # with atomics (the Mojo kernels, and torch's index_add_ on CUDA), so their
    # order, and the rounding, vary between calls even without batching
    diff = torch.abs(recon_no_batch - recon_with_batch).max()
    assert diff <= 1e-6 * recon_no_batch.abs().max()


GEOMETRIES = ["scales", "stage2tomo_scale_shear"]


def _with_geometry(tilt_series, geometry):
    """A copy of `tilt_series` whose projection is not just the tilt rotation."""
    tilt_series = tilt_series.copy()
    n_tilts = len(tilt_series.tilt_angles)
    if geometry == "scales":
        tilt_series.scales = 1 + 0.05 * torch.linspace(-1, 1, n_tilts) ** 2
    else:  # stage2tomo is an arbitrary transform, not only a rotation
        shear_scale = torch.eye(4)
        shear_scale[1, 2] = 0.1  # y += 0.1 x
        shear_scale[0, 0] = 1.05  # z scaled
        tilt_series.stage2tomo = shear_scale @ Rz(torch.tensor(37.0))
    return tilt_series


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_reconstruct_subvolume_inserts_with_projection_transpose(
    geometry, tmp_path, monkeypatch
):
    """Slices are inserted with the transpose of the tomogram -> detector
    projection (Fourier slice theorem: for d = L p, detector frequency k lies at
    volume frequency L^T k). That includes tomo2stage, which the default
    identity would not exercise, and the per-tilt scales."""
    import torch_reconstruct_tomogram.reconstruct as reconstruct_module

    tilt_series = _with_geometry(make_tilt_series(tmp_path), geometry)
    captured = {}
    real_insert = reconstruct_module.insert_central_slices_rfft_3d_multichannel

    def spy(*args, **kwargs):
        captured["rotation_matrices"] = kwargs["rotation_matrices"].clone()
        return real_insert(*args, **kwargs)

    monkeypatch.setattr(
        reconstruct_module, "insert_central_slices_rfft_3d_multichannel", spy
    )
    reconstruct_subvolume(tilt_series, torch.zeros(3), sidelength=8)

    projection = (
        tilt_series.projection_matrices[:, :3, :3] @ tilt_series.tomo2stage[:3, :3]
    )
    assert torch.allclose(captured["rotation_matrices"], projection.mT, atol=1e-6)


@pytest.mark.parametrize(("kwargs", "floor"), [({}, 2.0), ({"weight_floor": 1.0}, 1.0)])
def test_reconstruct_subvolume_clamps_insertion_weights(
    kwargs, floor, tmp_path, monkeypatch
):
    """A frequency inserted with total weight w below the floor (2 by default)
    keeps the fraction w / floor of its value. Dividing by w itself would
    amplify sparsely sampled frequencies into noise."""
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
            tilt_series, torch.zeros(3), sidelength=8, preprocess=False, **kwargs
        )

    tilt_series = make_tilt_series(tmp_path)
    well_sampled = reconstruct_with_weight(4.0)
    at_floor = reconstruct_with_weight(floor)
    sparsely_sampled = reconstruct_with_weight(0.25 * floor)
    torch.testing.assert_close(at_floor, well_sampled)
    torch.testing.assert_close(sparsely_sampled, 0.25 * well_sampled)


def test_weight_floor_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="weight_floor must be positive"):
        reconstruct_subvolume(
            make_tilt_series(tmp_path), torch.zeros(3), sidelength=8, weight_floor=0
        )


@pytest.mark.parametrize("function", ["subvolume", "tomogram"])
def test_cos_tilt_weighting_scales_each_tilt(function, tmp_path):
    """On by default: the same as multiplying each image by cos(tilt) first."""
    tilt_series = make_tilt_series(tmp_path)
    images = load_tilt_series_images(tilt_series)
    cos_tilt = torch.cos(torch.deg2rad(tilt_series.tilt_angles))[:, None, None]

    def reconstruct(images, **kwargs):
        kwargs |= {"images": images, "sidelength": 8, "preprocess": False}
        if function == "subvolume":
            return reconstruct_subvolume(tilt_series, torch.zeros(3), **kwargs)
        return reconstruct_tomogram(tilt_series, (16, 16, 16), **kwargs)

    default = reconstruct(images)
    unweighted = reconstruct(images, cos_tilt_weighting=False)
    assert not torch.allclose(default, unweighted)
    weighted_images = reconstruct(images * cos_tilt, cos_tilt_weighting=False)
    torch.testing.assert_close(default, weighted_images, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("parameter", ["sample_translations", "tilt_angles", "scales"])
def test_reconstruct_subvolume_is_differentiable(parameter, tmp_path, monkeypatch):
    """Gradients reach the geometry, through the insertion rotations only if needed.

    The rotations do not depend on the translations, so tracking them there would
    only cost time in the backward pass.
    """
    import torch_reconstruct_tomogram.reconstruct as reconstruct_module

    tilt_series = make_tilt_series(tmp_path)
    tilt_series.sample_translations = torch.full((3, 2), 0.5)
    leaf = getattr(tilt_series, parameter).detach().clone().requires_grad_(True)
    setattr(tilt_series, parameter, leaf)
    tracked = {}
    real_insert = reconstruct_module.insert_central_slices_rfft_3d_multichannel

    def spy(*args, **kwargs):
        tracked["rotations"] = kwargs["rotation_matrices"].requires_grad
        return real_insert(*args, **kwargs)

    monkeypatch.setattr(
        reconstruct_module, "insert_central_slices_rfft_3d_multichannel", spy
    )
    subvolume = reconstruct_subvolume(tilt_series, torch.zeros(3), sidelength=8)
    subvolume.pow(2).sum().backward()
    assert tracked["rotations"] == (parameter != "sample_translations")
    assert torch.isfinite(leaf.grad).all()
    assert leaf.grad.abs().sum() > 0


@pytest.mark.parametrize("function", ["subvolume", "tomogram"])
def test_preloaded_images_equal_images_from_disk(function, tmp_path):
    tilt_series = make_tilt_series(tmp_path)
    if function == "subvolume":
        point = torch.tensor([0.0, 0.0, 0.0])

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
    ("function", "edge_taper", "output_pixel_spacing", "width"),
    [  # width in input pixels
        ("subvolume", 16, None, 16),
        ("subvolume", 8, 2.0, 16),
        ("subvolume", 0, None, 0),
        ("tomogram", 8, 2.0, 16),
    ],
)
def test_edge_taper_fades_image_borders_in_output_voxels(
    function, edge_taper, output_pixel_spacing, width, tmp_path, monkeypatch
):
    import torch_reconstruct_tomogram.reconstruct as reconstruct_module

    captured = {}
    real_padded_images = reconstruct_module._PaddedImages

    def spy(images, n):
        captured["images"] = images.clone()
        return real_padded_images(images, n)

    monkeypatch.setattr(reconstruct_module, "_PaddedImages", spy)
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
    assert subvolume.dtype == torch.float32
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


def test_reconstructs_off_centre_point_at_its_position(tmp_path):
    """A blob at a known position z, y, x in the sample comes out there.

    Its projections are written out: tilting by t about y takes it to
    x cos(t) + z sin(t), and y stays.
    """
    size = 64
    point = torch.tensor([6.0, -9.0, 11.0])
    tilt_series = make_tilt_series(tmp_path, size=size)
    z, y, x = point
    tilts = torch.deg2rad(tilt_series.tilt_angles)
    x_projected = x * torch.cos(tilts) + z * torch.sin(tilts)
    pixels = torch.arange(size) - size // 2
    profile_y = torch.exp(-0.5 * (pixels - y) ** 2)
    profile_x = torch.exp(-0.5 * (pixels - x_projected[:, None]) ** 2)
    kwargs = {
        "sidelength": 16,
        "images": profile_y[:, None] * profile_x[:, None, :],  # (tilt, y, x)
        "preprocess": False,
    }

    tomogram = reconstruct_tomogram(tilt_series, (32, 40, 48), **kwargs)
    assert _argmax_zyx(tomogram) == (16 + 6, 20 - 9, 24 + 11)
    around_point = reconstruct_subvolume(tilt_series, point, **kwargs)
    assert _argmax_zyx(around_point) == (8, 8, 8)
    beside_point = reconstruct_subvolume(
        tilt_series, point - torch.tensor([1.0, -2.0, 3.0]), **kwargs
    )
    assert _argmax_zyx(beside_point) == (8 + 1, 8 - 2, 8 + 3)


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


def test_gridding_correction_divides_by_sinc2(tmp_path):
    """On by default; the corrected result is the uncorrected one over sinc^2."""
    tilt_series = make_tilt_series(tmp_path)
    point = torch.zeros(3)
    corrected = reconstruct_subvolume(tilt_series, point, sidelength=8)
    uncorrected = reconstruct_subvolume(
        tilt_series, point, sidelength=8, gridding_correction=False
    )
    sinc2 = gridding_correction(16, "linear", crop=8)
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


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_reconstruction_follows_non_rotation_geometry(geometry, tmp_path):
    """Points away from the subvolume center come out as sharp as with only the
    tilt rotation when the projection also rotates (stage2tomo), scales
    (per-tilt scales) or shears (stage2tomo)."""
    g = torch.Generator().manual_seed(0)
    points = (torch.rand(30, 3, generator=g) - 0.5) * torch.tensor([16.0, 44.0, 44.0])
    points = points[points[:, 1:].norm(dim=-1) > 12]  # away from the center
    rotation_only = make_tilt_series(tmp_path)  # images are rendered in memory
    other = _with_geometry(rotation_only, geometry)
    baseline = _point_peaks(rotation_only, points).mean()
    assert _point_peaks(other, points).mean() > 0.9 * baseline
