"""Tests for DeformationField resampling, construction and devices."""

import pytest
import torch

from torch_motion_correction.deformation_field import (
    DeformationField,
    _control_points_from_samples,
)
from torch_motion_correction.optimization_state import OptimizationState


def _sample_points(n: int = 200) -> torch.Tensor:
    return torch.rand(n, 3, generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
def test_resample_to_same_resolution_reproduces_field(grid_type):
    torch.manual_seed(0)
    field = DeformationField(torch.randn(2, 5, 4, 3), grid_type=grid_type)
    resampled = field.resample((5, 4, 3))
    points = _sample_points()
    with torch.no_grad():
        torch.testing.assert_close(resampled(points), field(points), atol=1e-4, rtol=0)


def test_resample_to_bspline_passes_through_knot_values():
    torch.manual_seed(0)
    field = DeformationField(torch.randn(2, 5, 4, 3), grid_type="catmull_rom")
    bspline = field.resample((5, 4, 3), grid_type="bspline")
    assert bspline.grid_type == "bspline"
    t, y, x = (torch.linspace(0, 1, n) for n in (5, 4, 3))
    knots = torch.stack(torch.meshgrid(t, y, x, indexing="ij"), dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(bspline(knots), field(knots), atol=1e-4, rtol=0)


@pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
def test_from_frame_shifts_passes_through_shifts(grid_type):
    torch.manual_seed(0)
    shifts = torch.randn(7, 2)
    field = DeformationField.from_frame_shifts(
        shifts, pixel_spacing=2.0, grid_type=grid_type
    )
    frames = torch.stack(
        [torch.linspace(0, 1, 7), torch.zeros(7), torch.zeros(7)], dim=-1
    )
    with torch.no_grad():
        torch.testing.assert_close(field(frames), 2.0 * shifts, atol=1e-4, rtol=0)


@pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
def test_from_initial_field_base_reproduces_initial_field(grid_type):
    torch.manual_seed(0)
    initial = DeformationField(torch.randn(2, 5, 4, 3))
    new_field, base_field = DeformationField.from_initial_field(
        resolution=(5, 4, 3),
        initial_field=initial,
        grid_type=grid_type,
        device=torch.device("cpu"),
    )
    assert base_field.data.grad_fn is None
    assert not base_field.data.requires_grad
    # The base passes through the initial field at the control points, up to the
    # constant per axis that the mean removal takes out
    t, y, x = (torch.linspace(0, 1, n) for n in (5, 4, 3))
    knots = torch.stack(torch.meshgrid(t, y, x, indexing="ij"), dim=-1)
    with torch.no_grad():
        difference = base_field(knots) - initial(knots)
        torch.testing.assert_close(
            difference,
            difference.mean(dim=(0, 1, 2)).expand_as(difference),
            atol=1e-4,
            rtol=0,
        )
        torch.testing.assert_close(new_field(knots), torch.zeros_like(difference))


@pytest.mark.parametrize("n_fit", [None, (3, 4), (2, 2)])
def test_control_points_from_samples_extend_bilinear_values(n_fit):
    y, x = torch.linspace(0.125, 0.875, 6), torch.linspace(0.1, 0.9, 5)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    values = torch.stack([1 + 2 * yy - 3 * xx, yy * xx])[:, None].expand(2, 3, 6, 5)
    field = DeformationField(_control_points_from_samples(values, (y, x), n_fit))

    # The field passes through the values, and beyond them goes on as they do,
    # however few control points are fitted to them
    points = _sample_points()
    py, px = points[:, 1], points[:, 2]
    expected = torch.stack([1 + 2 * py - 3 * px, py * px], dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(field(points), expected, atol=1e-5, rtol=0)


def test_control_points_from_samples_do_not_amplify_noise_at_edges():
    y, x = torch.linspace(0.125, 0.875, 6), torch.linspace(0.1, 0.9, 5)
    noise = torch.randn(2, 1000, 6, 5, generator=torch.Generator().manual_seed(0))
    control_points = _control_points_from_samples(noise, (y, x))

    # Control points fitted so the spline passes through the samples put 8 times
    # their noise at the corners, less than a sample spacing beyond them
    corners = control_points[..., [0, -1], :][..., [0, -1]]
    assert corners.std() < 1.5 * noise.std()


def test_control_points_from_samples_average_noise_with_fewer_fit_points():
    y = x = torch.linspace(0.07, 0.93, 13)
    noise = torch.randn(2, 100, 13, 13, generator=torch.Generator().manual_seed(0))
    tt, yy, xx = torch.meshgrid(torch.linspace(0, 1, 100), y, x, indexing="ij")
    samples = torch.stack([tt, yy, xx], dim=-1)

    def noise_at_samples(n_fit: tuple[int, int] | None) -> torch.Tensor:
        field = DeformationField(_control_points_from_samples(noise, (y, x), n_fit))
        with torch.no_grad():
            return field(samples).std()

    # 4 control points per axis fitted to the 13 samples leave 0.48 times the noise
    # that a spline through the samples leaves there
    assert noise_at_samples((4, 4)) < 0.6 * noise_at_samples(None)


def test_to_same_device_returns_same_field():
    field = DeformationField(torch.zeros(2, 3, 2, 2))
    assert field.to("cpu") is field
    assert field.to(torch.device("cpu")) is field


def test_optimization_state_copies_field():
    data = torch.zeros(2, 3, 2, 2)
    state = OptimizationState(deformation_field=data, loss=0.0, step=0)
    data += 1
    assert state.deformation_field.abs().max() == 0
