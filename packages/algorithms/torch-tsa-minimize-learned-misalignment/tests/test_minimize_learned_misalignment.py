import dataclasses

import pytest
import torch
from torch_cryo_image_models import TiltSeries
from torch_estimate_tomogram_misalignment import MisalignmentScorer

import torch_tsa_minimize_learned_misalignment as tmlm
import torch_tsa_minimize_learned_misalignment.minimize as minimize_module
from torch_tsa_minimize_learned_misalignment import (
    MovementGrid,
    ScoringProblem,
    Step,
    alignment_error,
    crop_for_downsampling,
    evaluate,
    fourier_downsample,
    minimize_learned_misalignment,
    patch_positions,
    patch_sample_fractions,
    patch_scores,
    preprocess_images,
    prune_patches,
    run_anchoring,
    select_sample_patches,
)
from torch_tsa_minimize_learned_misalignment._geometry import recentre
from torch_tsa_minimize_learned_misalignment._objective import _evaluate
from torch_tsa_minimize_learned_misalignment._optimize import (
    CurvatureMemory,
    _lbfgs_step,
)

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


def test_preprocess_images_normalises_and_removes_planes():
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(80.0), indexing="ij")
    noise = torch.randn(3, 64, 80, generator=g)
    images = noise + 0.5 * xx - 0.3 * yy + 7
    out = preprocess_images(images, patch_size=PATCH)
    assert out.shape == images.shape
    torch.testing.assert_close(
        out.mean(dim=(-2, -1)), torch.zeros(3), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        out.std(dim=(-2, -1), unbiased=False), torch.ones(3), atol=1e-5, rtol=0
    )
    # the least-squares plane is removed exactly, so the plane leaves no trace
    torch.testing.assert_close(
        out, preprocess_images(noise, patch_size=PATCH), atol=1e-4, rtol=0
    )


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


def test_movement_grid_constant_nodes_shift_uniformly_and_is_differentiable():
    n_tilts, image_shape = 4, (3000.0, 4000.0)
    g = torch.Generator().manual_seed(1)
    per_tilt = torch.randn(n_tilts, 2, generator=g) * 20  # (x, y) per tilt
    leaf = per_tilt[..., None, None].expand(n_tilts, 2, 3, 3).clone()
    leaf.requires_grad_(True)
    points = (torch.rand(50, n_tilts, 2, generator=g) - 0.5) * torch.tensor(image_shape)
    shifts = MovementGrid(leaf, image_shape)(points)
    # the movement is subtracted, and shifts are (y, x)
    expected = (-per_tilt.flip(-1)).expand(50, n_tilts, 2)
    torch.testing.assert_close(shifts, expected, atol=1e-4, rtol=1e-5)
    shifts.sum().backward()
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


def _loss_and_grad(ts, problem):
    t = ts.copy()
    delta = torch.zeros_like(t.sample_translations, requires_grad=True)
    t.sample_translations = t.sample_translations + delta
    return evaluate(t, problem), delta.grad


def test_chunk_size_changes_neither_loss_nor_gradient():
    ts = make_tilt_series()
    loss, grad = _loss_and_grad(ts, make_problem(ts, batch_size=8))
    for chunk in (3, 16):
        problem = dataclasses.replace(make_problem(ts, batch_size=8), chunk_size=chunk)
        chunked_loss, chunked_grad = _loss_and_grad(ts, problem)
        assert chunked_loss == pytest.approx(loss, rel=1e-5)
        torch.testing.assert_close(chunked_grad, grad, rtol=1e-4, atol=1e-7)


def test_prune_patches_keeps_precise_patches_and_their_gradient_weights():
    ts = make_tilt_series()
    problem = make_problem(ts, batch_size=8)
    assert prune_patches(ts, problem, 1.0).positions is problem.positions
    _, lp = patch_scores(ts, problem)
    p = lp.double().exp()
    pruned = prune_patches(ts, problem, 0.5)
    kept = (problem.positions[:, None] == pruned.positions[None]).all(-1).any(1)
    assert 0 < kept.sum() < len(p)
    assert p[kept].sum() >= 0.5 * p.sum()
    assert p[kept].min() >= p[~kept].max()
    weights = problem.patch_gradient_weights()
    torch.testing.assert_close(pruned.gradient_weights, weights[kept])
    with pytest.raises(ValueError):
        prune_patches(ts, problem, 0.0)


def test_patch_sample_fractions_reads_the_mask_in_the_volume_frame():
    # sample in the half of the volume with x > 0, mask at its own pixel size
    volume = (200.0, 400.0, 400.0)
    mask = torch.zeros(10, 20, 20)
    mask[..., 10:] = 1
    positions = torch.tensor(
        [[0.0, 0.0, 100.0], [0.0, 0.0, -100.0], [0.0, 0.0, 0.0], [0.0, 100.0, 200.0]]
    )
    fractions = patch_sample_fractions(mask, volume, positions, patch_extent=80.0)
    # the last box is half outside the volume; only its inside half counts
    torch.testing.assert_close(
        fractions, torch.tensor([1.0, 0.0, 0.5, 1.0]), atol=0.05, rtol=0
    )
    outside = torch.tensor([[0.0, 0.0, 500.0]])
    assert patch_sample_fractions(mask, volume, outside, patch_extent=80.0) == 0


def test_select_sample_patches_keeps_masked_patches_and_their_weights():
    ts = make_tilt_series()
    problem = make_problem(ts, batch_size=8)
    volume = (160.0, 480.0, 480.0)
    mask = torch.zeros(16, 48, 48)
    mask[:, :, 24:] = 1  # x > 0
    selected = select_sample_patches(problem, mask, volume, 0.5)
    expected = problem.positions[:, 2] > 0
    torch.testing.assert_close(selected.positions, problem.positions[expected])
    weights = problem.patch_gradient_weights()
    torch.testing.assert_close(selected.gradient_weights, weights[expected])
    with pytest.raises(ValueError, match="mask"):
        select_sample_patches(problem, torch.zeros(4, 4, 4), volume, 0.1)


def test_minimize_with_full_sample_mask_matches_no_mask():
    ts = make_tilt_series(n_tilts=7)
    images = torch.randn(7, 60, 60)
    kwargs = {
        "sample_thickness": 160.0,
        "schedule": (Step(1, 1, "global"),),
        "patch_size": PATCH,
        "models": {1: make_model(1)},
    }
    plain = minimize_learned_misalignment(ts, images, **kwargs)
    masked = minimize_learned_misalignment(
        ts, images, sample_mask=torch.ones(4, 6, 6), **kwargs
    )
    # every patch is kept, so the first evaluation is the same
    assert masked.losses[0][0] == pytest.approx(plain.losses[0][0], rel=1e-5)
    with pytest.raises(ValueError, match="mask"):
        minimize_learned_misalignment(
            ts, images, sample_mask=torch.zeros(4, 6, 6), **kwargs
        )


def test_gradient_factor_gives_the_gradient_of_the_loss():
    ts = make_tilt_series()
    problem = make_problem(ts, batch_size=8)
    _, lp = patch_scores(ts, problem)
    _, grad = _loss_and_grad(ts, problem)
    _, factor = _evaluate(ts, problem, backward=False)
    # reference: every patch's own gradient, weighted by its precision
    expected = torch.zeros_like(grad)
    for i in range(len(problem.positions)):
        one = dataclasses.replace(
            problem, positions=problem.positions[i : i + 1], gradient_weights=None
        )
        expected += _loss_and_grad(ts, one)[1] / lp.exp().sum()
    torch.testing.assert_close(grad * factor, expected, rtol=1e-3, atol=1e-6)


def _quadratic(x, target, curvature):
    def loss_fn():
        loss = (curvature * (x - target) ** 2).sum()
        (3 * loss).backward()  # a rescaled gradient, as `evaluate` gives
        return loss.item(), 1 / 3

    return loss_fn


def _fast_quadratic(seed, memory, max_eval):
    curvature = torch.logspace(-3, 0, 20)
    target = torch.randn(20, generator=torch.Generator().manual_seed(seed)) * 20
    x = torch.zeros(20, requires_grad=True)
    loss_fn = _quadratic(x, target, curvature)
    losses = _lbfgs_step(x, loss_fn, {"max_eval": max_eval}, memory)
    # the last loss is that of the parameters returned
    assert loss_fn()[0] == pytest.approx(losses[-1], rel=1e-3, abs=1e-6)
    return losses


def test_fast_lbfgs_step_starts_from_the_curvature_of_the_previous_problem():
    memory = CurvatureMemory()
    first = _fast_quadratic(0, memory, max_eval=25)
    assert first[-1] < 0.05 * first[0]
    # the same new problem, with and without what the first one taught
    warm = _fast_quadratic(1, memory, max_eval=6)
    cold = _fast_quadratic(1, CurvatureMemory(), max_eval=6)
    assert warm[0] == cold[0]
    assert warm[-1] < 0.5 * cold[-1]


def test_minimize_fast_improves_the_loss_with_fresh_curvature_per_round(monkeypatch):
    memories = []
    optimize_global = minimize_module.optimize_global

    def spy(ts, problem, lbfgs_options, memory):
        memories.append(memory)
        return optimize_global(ts, problem, lbfgs_options, memory)

    monkeypatch.setattr(minimize_module, "optimize_global", spy)
    result = minimize_learned_misalignment(
        make_tilt_series(n_tilts=7),
        torch.randn(7, 60, 60, generator=torch.Generator().manual_seed(0)),
        sample_thickness=160.0,
        schedule=(
            Step(1, 1, "anchoring"),
            Step(3, 1, "global"),
            Step(5, 1, (2, 2)),
            Step(6, 1, (3, 3)),
        ),
        patch_size=PATCH,
        models={i: make_model(i) for i in (1, 3, 5, 6)},
        fast=True,
    )
    # every anchoring round and the global step are fast, each from no curvature
    assert len(memories) > 2
    assert all(isinstance(m, CurvatureMemory) for m in memories)
    assert len({id(m) for m in memories}) == len(memories)
    assert result.movement_nodes.shape == (7, 2, 3, 3)
    assert all(losses[-1] <= losses[0] for losses in result.losses[1:])
    # 15 evaluations per grid step; the returned loss may be repeated
    assert all(len(losses) <= 17 for losses in result.losses[2:])
