import numpy as np
import pytest
import torch
from torch_estimate_tomogram_misalignment import MisalignmentScorer
from torch_tilt_series import TiltSeries
from torch_tilt_series.io import _warp_local_shifts_2d

import torch_minimize_learned_misalignment as tmlm
from torch_minimize_learned_misalignment import (
    MovementGrid,
    ScoringProblem,
    Step,
    alignment_error,
    crop_for_downsampling,
    evaluate,
    fourier_downsample,
    minimize_learned_misalignment,
    patch_positions,
    patch_scores,
    preprocess_images,
    run_anchoring,
)
from torch_minimize_learned_misalignment._geometry import recentre

PATCH = 16


def make_tilt_series(n_tilts=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    return TiltSeries(
        tilt_angles=torch.linspace(-60, 60, n_tilts),
        tilt_axis_angle=torch.tensor(85.0),
        sample_translations=torch.randn(n_tilts, 2, generator=g) * 5,
        pixel_spacing=10.0,
    )


def make_model(seed=0):
    torch.manual_seed(seed)
    return MisalignmentScorer().eval().requires_grad_(False)


def make_problem(tilt_series, batch_size=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(len(tilt_series.tilt_angles), 48, 48, generator=g)
    return ScoringProblem(
        images=preprocess_images(images, patch_size=PATCH),
        pixel_spacing=10.0,
        positions=patch_positions((160.0, 480.0, 480.0), 10.0, PATCH, 0.1),
        model=make_model(seed),
        patch_size=PATCH,
        batch_size=batch_size,
    )


def test_imports_with_version():
    assert isinstance(tmlm.__version__, str)


def test_crop_for_downsampling_keeps_centre_pixel():
    images = torch.arange(1 * 31 * 47, dtype=torch.float32).reshape(1, 31, 47)
    cropped = crop_for_downsampling(images, 3)
    h, w = cropped.shape[-2:]
    assert h % 6 == 0 and w % 6 == 0
    assert cropped[0, h // 2, w // 2] == images[0, 31 // 2, 47 // 2]


def test_fourier_downsample_matches_band_limit_and_rejects_bad_shapes():
    x = torch.randn(2, 24, 36)
    y = fourier_downsample(x, 3)
    assert y.shape == (2, 8, 12)
    # a band-limited image survives exactly
    yy, xx = torch.meshgrid(torch.arange(24.0), torch.arange(36.0), indexing="ij")
    smooth = torch.cos(2 * torch.pi * yy / 24) + torch.sin(2 * torch.pi * 2 * xx / 36)
    torch.testing.assert_close(fourier_downsample(smooth, 3), smooth[::3, ::3])
    with pytest.raises(ValueError, match="divisible"):
        fourier_downsample(torch.randn(25, 36), 3)


@pytest.mark.parametrize("plane_fit", ["warp", "lstsq"])
def test_preprocess_images_normalises_and_removes_planes(plane_fit):
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(80.0), indexing="ij")
    images = torch.randn(3, 64, 80, generator=g) + 0.5 * xx - 0.3 * yy + 7
    out = preprocess_images(images, patch_size=PATCH, plane_fit=plane_fit)
    assert out.shape == images.shape
    torch.testing.assert_close(
        out.mean(dim=(-2, -1)), torch.zeros(3), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        out.std(dim=(-2, -1), unbiased=False), torch.ones(3), atol=1e-5, rtol=0
    )
    with pytest.raises(ValueError, match="plane_fit"):
        preprocess_images(images, plane_fit="median")


def test_patch_positions_match_missalignment_grid():
    # 6480 x 6240 x 1500 Å at 10 Å/px: 8 x 8 x 2 patches (miss-alignment
    # generate_position_grid), outer centres half a patch from the edges
    positions = patch_positions((1500.0, 6240.0, 6480.0), 10.0, 96, 0.1)
    assert positions.shape == (128, 3)
    assert torch.allclose(
        positions.min(0).values, torch.tensor([-270.0, -2640.0, -2760.0])
    )
    assert torch.allclose(
        positions.max(0).values, torch.tensor([270.0, 2640.0, 2760.0])
    )
    # an axis shorter than a patch gets one centred patch
    assert patch_positions((500.0, 2000.0, 2000.0), 10.0, 96, 0.1)[:, 0].eq(0).all()


def test_movement_grid_matches_warp_xml_loader_and_is_differentiable():
    n_tilts, image_shape = 4, (3000.0, 4000.0)
    g = torch.Generator().manual_seed(1)
    nodes = torch.randn(n_tilts, 2, 3, 3, generator=g) * 20
    reference = _warp_local_shifts_2d(
        nodes[:, 0].numpy(),
        nodes[:, 1].numpy(),
        np.arange(n_tilts),
        (image_shape[1], image_shape[0]),
        "cpu",
    )
    points = (torch.rand(50, n_tilts, 2, generator=g) - 0.5) * torch.tensor(image_shape)
    leaf = nodes.clone().requires_grad_(True)
    ours = MovementGrid(leaf, image_shape)(points)
    torch.testing.assert_close(ours, reference(points), atol=1e-3, rtol=1e-4)
    ours.sum().backward()
    assert leaf.grad is not None and leaf.grad.abs().sum() > 0


def test_movement_grid_passes_through_nodes():
    nodes = torch.randn(1, 2, 3, 3)
    grid = MovementGrid(nodes, (300.0, 300.0))
    at_nodes = torch.tensor([[[-150.0, -150.0]], [[0.0, 150.0]]])  # (y, x)
    shifts = grid(at_nodes)
    torch.testing.assert_close(shifts[0, 0], -nodes[0, :, 0, 0].flip(-1))
    torch.testing.assert_close(shifts[1, 0], -nodes[0, :, 1, 2].flip(-1))


def test_recentre_pins_zero_tilt_and_is_a_3d_shift():
    ts = make_tilt_series()
    before = ts.sample_translations.clone()
    ts.sample_translations = before + torch.randn_like(before) * 3
    after_opt = ts.sample_translations.clone()
    recentre(ts, before)
    z = int(ts.tilt_angles.abs().argmin())
    torch.testing.assert_close(ts.sample_translations[z], before[z])
    # recentring only removed a projected 3D shift: gauge-free error unchanged
    ref = make_tilt_series()
    ref.sample_translations = after_opt
    rms, _ = alignment_error(ts, ref)
    assert rms < 1e-3


def test_alignment_error_ignores_projected_3d_shift():
    ref = make_tilt_series()
    ts = ref.copy()
    shift_zyx = torch.tensor([30.0, -12.0, 7.0])
    ts.sample_translations = (
        ref.sample_translations + ref.projection_matrices[:, 1:3, :3] @ shift_zyx
    )
    rms, per_tilt = alignment_error(ts, ref)
    assert rms < 1e-3 and per_tilt.shape == (9,)
    ts.sample_translations = ts.sample_translations + torch.randn(9, 2) * 4
    assert alignment_error(ts, ref)[0] > 1.0


def test_evaluate_returns_precision_weighted_mean_and_reaches_translations():
    ts = make_tilt_series()
    problem = make_problem(ts)
    s, lp = patch_scores(ts, problem)
    p = lp.exp()
    delta = torch.zeros_like(ts.sample_translations, requires_grad=True)
    ts.sample_translations = ts.sample_translations + delta
    value = evaluate(ts, problem)
    assert value == pytest.approx(((s * p).sum() / p.sum()).item(), rel=1e-4)
    assert delta.grad is not None and delta.grad.abs().sum() > 0


def test_evaluate_gradient_scale_follows_upstream_batch_weighting():
    # upstream backpropagates sum(s p) * batch / n per batch: with equal
    # batches the gradient scales with the batch size
    ts = make_tilt_series()
    grads = []
    for batch_size in (16, 8):
        problem = make_problem(ts, batch_size=batch_size)
        assert len(problem.positions) == 16
        t = ts.copy()
        delta = torch.zeros_like(t.sample_translations, requires_grad=True)
        t.sample_translations = t.sample_translations + delta
        evaluate(t, problem)
        grads.append(delta.grad)
    torch.testing.assert_close(grads[0], 2 * grads[1], rtol=1e-3, atol=1e-6)


def test_run_anchoring_preserves_outer_chain():
    ts = make_tilt_series(n_tilts=9)
    order = torch.argsort(ts.tilt_angles).tolist()
    original = ts.sample_translations.clone()
    calls = []

    def optimize_fn(t):
        calls.append(t.sample_translations.clone())
        g = torch.Generator().manual_seed(len(calls))
        t.sample_translations = t.sample_translations + torch.randn(9, 2, generator=g)
        return t, [10.0 - len(calls)]

    _out, losses = run_anchoring(ts, optimize_fn, initial_reliable_fraction=0.5)
    # 9 tilts, 4 reliable -> 2 unreliable per side -> 2 anchored rounds + final
    assert len(calls) == 3
    assert losses == [9.0, 8.0, 7.0]
    # the second round starts from the anchored first round: the outermost
    # tilt keeps its original offset to its inner neighbour
    second = calls[1]
    torch.testing.assert_close(
        second[order[0]] - second[order[1]], original[order[0]] - original[order[1]]
    )
    torch.testing.assert_close(
        second[order[-1]] - second[order[-2]], original[order[-1]] - original[order[-2]]
    )


def test_minimize_runs_schedule_and_leaves_input_untouched():
    ts = make_tilt_series(n_tilts=7)
    before = ts.sample_translations.clone()
    images = torch.randn(7, 60, 60)
    schedule = (Step(1, 2, "global"), Step(5, 1, (2, 2)))
    seen = []
    result = minimize_learned_misalignment(
        ts,
        images,
        sample_thickness=160.0,
        schedule=schedule,
        patch_size=PATCH,
        models={1: make_model(1), 5: make_model(5)},
        callback=lambda i, step, t, losses: seen.append((i, step)),
    )
    assert [i for i, _ in seen] == [0, 1]
    torch.testing.assert_close(ts.sample_translations, before)
    assert result.movement_nodes.shape == (7, 2, 2, 2)
    assert len(result.losses) == 2 and all(len(x) > 0 for x in result.losses)
    assert isinstance(result.tilt_series.local_shifts_2d, MovementGrid)
    assert result.tilt_series.pixel_spacing == 10.0


def test_minimize_rejects_wrong_pixel_spacing():
    ts = make_tilt_series()
    ts.pixel_spacing = 5.0
    with pytest.raises(ValueError, match=r"10\.0"):
        minimize_learned_misalignment(
            ts, torch.randn(9, 32, 32), sample_thickness=100.0
        )
