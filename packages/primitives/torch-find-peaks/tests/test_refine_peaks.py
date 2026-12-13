import pandas as pd
import pytest
import torch
from _utils import create_test_image, create_test_volume
from torch_grid_utils import coordinate_grid

from torch_find_peaks.gaussians import Gaussian2D, Gaussian3D
from torch_find_peaks.refine_peaks import (
    _fit_gaussians,
    refine_peaks_2d,
    refine_peaks_3d,
)


def test_refine_peaks_2d_basic():
    """Test basic functionality of 2D Gaussian fitting."""
    # Create test peaks with parameters [amplitude, y, x, sigma_y, sigma_x]
    peaks = torch.tensor([[4, 49, 52, 5, 5], [1, 31, 27, 2, 2]], dtype=torch.float32)
    data = create_test_image(size=100, peaks=peaks, noise_level=0.05)

    # Fit Gaussians to the peaks
    # peak_coords in [y, x] order
    fitted_params = refine_peaks_2d(
        data,
        peak_coords=torch.tensor([[45, 49], [30, 30]], dtype=torch.float32),
        boxsize=20,
        max_iterations=500,
        learning_rate=0.05,
        tolerance=1e-8,
    )

    # Check that we found the correct number of peaks
    assert len(fitted_params) == len(peaks)

    assert torch.allclose(fitted_params[0], peaks[0], atol=1e-1)
    assert torch.allclose(fitted_params[1], peaks[1], atol=1e-1)


def test_refine_peaks_3d_basic():
    """Test basic functionality of 3D Gaussian fitting."""
    # Create test peaks with parameters [amplitude, z, y, x, sigma_z, sigma_y, sigma_x]
    peaks = torch.tensor(
        [[4, 47, 50, 49, 5, 5, 5], [1, 32, 30, 28, 2, 2, 2]], dtype=torch.float32
    )
    data = create_test_volume(size=100, peaks=peaks, noise_level=0.05)

    # Fit Gaussians to the peaks
    # peak_coords in [z, y, x] order
    fitted_params = refine_peaks_3d(
        data,
        peak_coords=torch.tensor([[45, 49, 53], [28, 32, 30]], dtype=torch.float32),
        boxsize=20,
        max_iterations=500,
        learning_rate=0.05,
        tolerance=1e-8,
    )

    # Check that we found the correct number of peaks
    assert len(fitted_params) == len(peaks)

    assert torch.allclose(fitted_params[0], peaks[0], atol=1e-1)
    assert torch.allclose(fitted_params[1], peaks[1], atol=1e-1)


@pytest.mark.parametrize("boxsize", [20, 21])
def test_refine_peaks_2d_odd_and_even_boxsize(boxsize):
    """Odd boxes centre the crop at boxsize // 2 like even ones."""
    peaks = torch.tensor([[4, 49.3, 52.6, 3, 3]], dtype=torch.float32)
    data = create_test_image(size=100, peaks=peaks, noise_level=0.0)
    fitted = refine_peaks_2d(
        data,
        peak_coords=torch.tensor([[48.0, 51.0]]),
        boxsize=boxsize,
        max_iterations=500,
        learning_rate=0.05,
        tolerance=1e-10,
    )
    torch.testing.assert_close(fitted[0, 1:3], peaks[0, 1:3], atol=0.05, rtol=0)


@pytest.mark.parametrize("boxsize", [20, 21])
def test_refine_peaks_3d_odd_and_even_boxsize(boxsize):
    """3D refinement accepts odd boxes and recovers sub-voxel peak positions."""
    peaks = torch.tensor([[4, 47.4, 50.7, 49.2, 3, 3, 3]], dtype=torch.float32)
    data = create_test_volume(size=100, peaks=peaks, noise_level=0.0)
    fitted = refine_peaks_3d(
        data,
        peak_coords=torch.tensor([[46.0, 51.0, 50.0]]),
        boxsize=boxsize,
        max_iterations=500,
        learning_rate=0.05,
        tolerance=1e-10,
    )
    torch.testing.assert_close(fitted[0, 1:4], peaks[0, 1:4], atol=0.05, rtol=0)


DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=[
            pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="no MPS device"
            ),
            # PyTorch's own FFTs on MPS warn about resizing an output
            pytest.mark.filterwarnings(
                "ignore:An output with one or more elements was resized:UserWarning"
            ),
        ],
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_refine_peaks_2d_sigmas_are_yx(device):
    """An anisotropic peak: the sigmas come back in the coordinates' yx order."""
    peaks = torch.tensor([[4, 49.0, 52.0, 2.0, 4.0]])  # sigma_y=2, sigma_x=4
    data = create_test_image(size=100, peaks=peaks, noise_level=0.0).to(device)
    fitted = refine_peaks_2d(
        data,
        peak_coords=torch.tensor([[49.0, 52.0]], device=device),
        boxsize=24,
        max_iterations=1000,
        learning_rate=0.05,
        tolerance=1e-10,
        sigma_y=2.5,
        sigma_x=3.5,
    )
    torch.testing.assert_close(fitted[0, 3:].cpu(), peaks[0, 3:], atol=0.1, rtol=0)
    df = refine_peaks_2d(
        data.cpu(), peak_coords=peaks[:, 1:3], boxsize=24, return_as="dataframe"
    )
    assert list(df.columns) == ["amplitude", "y", "x", "sigma_y", "sigma_x"]


@pytest.mark.parametrize("device", DEVICES)
def test_refine_peaks_3d_sigmas_are_zyx(device):
    """An anisotropic peak: the sigmas come back in the coordinates' zyx order."""
    peaks = torch.tensor([[4, 47.0, 50.0, 49.0, 2.0, 3.0, 4.0]])  # z, y, x sigmas
    data = create_test_volume(size=100, peaks=peaks, noise_level=0.0).to(device)
    fitted = refine_peaks_3d(
        data,
        peak_coords=torch.tensor([[47.0, 50.0, 49.0]], device=device),
        boxsize=24,
        max_iterations=1000,
        learning_rate=0.05,
        tolerance=1e-10,
        sigma_z=3.0,
        sigma_y=3.0,
        sigma_x=3.0,
    )
    torch.testing.assert_close(fitted[0, 4:].cpu(), peaks[0, 4:], atol=0.1, rtol=0)


def _fit_with_autograd(boxes, params, max_iterations, learning_rate, tolerance):
    """Reference fit: autograd through the dense model, stopping check every step."""
    ndim = boxes.ndim - 1
    names = ["amplitude"]
    names += [f"center_{axis}" for axis in "zyx"[-ndim:]]
    names += [f"sigma_{axis}" for axis in "zyx"[-ndim:]]
    model = (Gaussian2D if ndim == 2 else Gaussian3D)(
        **{name: params[:, i].clone() for i, name in enumerate(names)}
    )
    shape = boxes.shape[1:]
    grid = coordinate_grid(shape, center=[s // 2 for s in shape]).to(boxes.dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    n_steps = 0
    for _ in range(max_iterations):
        optimizer.zero_grad()
        loss = ((model(grid) - boxes) ** 2).mean()
        if loss.item() < tolerance:
            break
        loss.backward()
        optimizer.step()
        n_steps += 1
        with torch.no_grad():
            model.amplitude.clamp_(min=0)
            for name in names[1 + ndim :]:
                getattr(model, name).clamp_(min=0.001)
    fitted = torch.stack([getattr(model, name) for name in names], dim=-1)
    return fitted.detach(), n_steps


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steps_per_check", [None, 1, 7])
@pytest.mark.parametrize("tolerance", [0.0, 1e-3])
@pytest.mark.parametrize("ndim", [2, 3])
def test_fit_gaussians_matches_autograd(ndim, tolerance, steps_per_check, device):
    """The fit and its stopping step match autograd, however often it is checked."""
    generator = torch.Generator().manual_seed(0)
    n, boxsize = 4, 11
    # distinct values per axis, so that mixed up axes would be noticed
    truth = torch.rand((n, 1 + 2 * ndim), generator=generator)
    truth[:, 0] += 1
    truth[:, 1 + ndim :] += 1.5
    names = ["amplitude", *(f"center_{a}" for a in "zyx"[-ndim:])]
    names += [f"sigma_{a}" for a in "zyx"[-ndim:]]
    model = (Gaussian2D if ndim == 2 else Gaussian3D)(
        **{name: truth[:, i] for i, name in enumerate(names)}
    )
    shape = (boxsize,) * ndim
    grid = coordinate_grid(shape, center=[boxsize // 2] * ndim)
    boxes = model(grid).detach()
    boxes = boxes + 0.01 * torch.randn(boxes.shape, generator=generator)
    initial = torch.tensor([1.0] + [0.0] * ndim + [1.0] * ndim).repeat(n, 1)

    kwargs = {"max_iterations": 150, "learning_rate": 0.02, "tolerance": tolerance}
    expected, n_steps = _fit_with_autograd(boxes, initial, **kwargs)
    # the tolerance stops the fit early, at a step that is not checked by default
    assert n_steps == 150 if tolerance == 0 else (n_steps < 150 and n_steps % 25 != 0)

    fitted, fitted_boxes = _fit_gaussians(
        boxes.to(device), initial.to(device), steps_per_check=steps_per_check, **kwargs
    )
    torch.testing.assert_close(fitted.cpu(), expected, atol=1e-4, rtol=0)
    assert fitted_boxes.shape == boxes.shape


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
def test_refine_peaks_accepts_dataframe_on_device(ndim, device):
    """Peaks as returned by `find_peaks` (float64, on the host) work on any device."""
    axes = list("zyx"[-ndim:])
    peak = [4.0, 25.4, 26.7, 24.2][: 1 + ndim] + [3.0] * ndim
    make_data = create_test_image if ndim == 2 else create_test_volume
    refine = refine_peaks_2d if ndim == 2 else refine_peaks_3d
    data = make_data(size=50, peaks=torch.tensor([peak]), noise_level=0.0)
    peaks = pd.DataFrame({axis: [25.0] for axis in axes} | {"height": [3.5]})
    fitted = refine(
        data.to(device), peaks, boxsize=20, learning_rate=0.05, tolerance=1e-8
    )
    assert fitted.device.type == device
    torch.testing.assert_close(
        fitted[0].cpu().float(), torch.tensor(peak), atol=0.05, rtol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
def test_refine_peaks_without_peaks(ndim, device):
    """No peaks in, no peaks out, on the device of the data."""
    refine = refine_peaks_2d if ndim == 2 else refine_peaks_3d
    data = torch.zeros((30,) * ndim, device=device)
    columns = [*"zyx"[-ndim:], "height"]
    empty_dataframe = pd.DataFrame({c: pd.Series(dtype="float32") for c in columns})
    for peaks in (torch.zeros((0, ndim)), empty_dataframe):
        fitted = refine(data, peaks, boxsize=10)
        assert fitted.shape == (0, 1 + 2 * ndim)
        assert fitted.dtype == torch.float32
        assert fitted.device.type == device
    if ndim == 3:
        diagnostic = refine(
            data, torch.zeros((0, 3)), boxsize=10, return_as="diagnostic"
        )
        assert diagnostic["refined_peaks"].shape == (0, 7)
        assert diagnostic["boxes"].shape == (0, 10, 10, 10)
