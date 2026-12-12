"""apply_deformation_field: the spline, the torch reference, and the Mojo kernels.

The torch path (a dense shift field from ``dense_shift_field``, then
``sample_image_2d``) is checked against torch-cubic-spline-grids, whose spline
semantics it promises, and the Mojo kernels on every device against the torch
path on the CPU. The gradients are checked against the torch path's autograd in
float64 and against finite differences of the kernels.
"""

import pytest
import torch
from _interpolation_cases import MOJO, deterministic_algorithms, requires_mojo

import torch_image_interpolation as tii
from torch_image_interpolation import (
    apply_deformation_field,
    dense_shift_field,
    sample_image_2d,
    use_backend,
)

SPLINES = ["catmull_rom", "bspline"]
INTERPOLATIONS = ["bicubic", "bilinear"]
MOJO_DEVICES = [
    pytest.param("cpu", marks=requires_mojo),
    MOJO.param("cuda"),
    MOJO.param("mps"),
]

# (t, h, w, nh, nw): widths that are and aren't a multiple of the CPU vector
# width, constant axes (one control point), and a field finer than the frame
CASES = [
    (3, 61, 77, 4, 5),
    (2, 40, 33, 1, 1),
    (2, 50, 37, 2, 7),
    (1, 20, 130, 3, 2),
    (2, 9, 12, 12, 16),
]


def _inputs(t, h, w, nh, nw, seed=0, amplitude=3.0):
    generator = torch.Generator().manual_seed(seed)
    frames = torch.randn((t, h, w), generator=generator)
    shifts = amplitude * torch.randn((t, 2, nh, nw), generator=generator)
    return frames, shifts


def _away_from_edges(shifts, spline, image_shape, margin=1e-3):
    """``(t, h, w)`` mask of pixels whose sample position is not on a frame edge.

    The sample there is zero outside and the edge value inside, so float32
    rounding of the shift may flip it between the implementations.
    """
    h, w = image_shape
    field = dense_shift_field(shifts.double(), image_shape, spline)
    y = torch.arange(h, dtype=torch.float64)[:, None] + field[:, 0]
    x = torch.arange(w, dtype=torch.float64)[None, :] + field[:, 1]
    keep = torch.ones_like(y, dtype=torch.bool)
    for position, size in ((y, h), (x, w)):
        for edge in (0, size - 1):
            keep &= (position - edge).abs() > margin
    return keep


@pytest.mark.parametrize("spline", SPLINES)
@pytest.mark.parametrize(("nh", "nw"), [(1, 1), (2, 3), (5, 4), (7, 9)])
def test_dense_shift_field_matches_torch_cubic_spline_grids(spline, nh, nw):
    grids = pytest.importorskip("torch_cubic_spline_grids")
    grid_class = {
        "catmull_rom": grids.CubicCatmullRomGrid2d,
        "bspline": grids.CubicBSplineGrid2d,
    }[spline]
    h, w = 23, 31
    control = torch.randn((2, nh, nw), generator=torch.Generator().manual_seed(3))
    grid = grid_class.from_grid_data(control)
    y = torch.arange(h) / (h - 1)
    x = torch.arange(w) / (w - 1)
    yx = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1)
    with torch.no_grad():
        expected = grid(yx.reshape(-1, 2)).reshape(h, w, 2).movedim(-1, 0)
    torch.testing.assert_close(
        dense_shift_field(control, (h, w), spline), expected, atol=5e-5, rtol=0
    )


@pytest.mark.parametrize("spline", SPLINES)
def test_torch_path_samples_at_pixel_plus_shift(spline):
    frames, shifts = _inputs(2, 17, 19, 3, 4)
    with use_backend("torch"):
        actual = apply_deformation_field(frames, shifts, spline=spline)
    pixels = torch.stack(
        torch.meshgrid(torch.arange(17.0), torch.arange(19.0), indexing="ij"), dim=-1
    )
    for i in range(2):
        coords = pixels + dense_shift_field(shifts[i], (17, 19), spline).movedim(0, -1)
        expected = sample_image_2d(frames[i], coords, interpolation="bicubic")
        torch.testing.assert_close(actual[i], expected)


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("spline", SPLINES)
@pytest.mark.parametrize("case", CASES, ids=str)
def test_mojo_matches_torch(device, spline, interpolation, case):
    frames, shifts = _inputs(*case)
    with use_backend("torch"):
        expected = apply_deformation_field(
            frames, shifts, spline=spline, interpolation=interpolation
        )
    with use_backend("mojo"):
        actual, total = apply_deformation_field(
            frames.to(device),
            shifts.to(device),
            spline=spline,
            interpolation=interpolation,
            output="both",
        )
    keep = _away_from_edges(shifts, spline, frames.shape[-2:])
    assert keep.float().mean() > 0.99
    torch.testing.assert_close(actual.cpu()[keep], expected[keep], atol=2e-4, rtol=0)
    # the sum is accumulated as the frames are made, in frame order
    torch.testing.assert_close(total.cpu(), actual.cpu().sum(0), atol=1e-5, rtol=0)


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("output", ["frames", "sum"])
def test_mojo_outputs_alone(device, output):
    frames, shifts = _inputs(3, 30, 41, 3, 3)
    frames, shifts = frames.to(device), shifts.to(device)
    with use_backend("mojo"):
        both = apply_deformation_field(frames, shifts, output="both")
        alone = apply_deformation_field(frames, shifts, output=output)
    torch.testing.assert_close(alone, both[0] if output == "frames" else both[1])


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_zero_and_whole_pixel_shifts(device, interpolation):
    frames, _ = _inputs(2, 24, 29, 1, 1)
    frames = frames.to(device)
    shifts = torch.zeros((2, 2, 3, 4), device=device)
    with use_backend("mojo"):
        torch.testing.assert_close(
            apply_deformation_field(frames, shifts, interpolation=interpolation),
            frames,
        )
        # a uniform (2, -3) pixel shift: output (y, x) is input (y + 2, x - 3)
        shifts[:, 0] = 2.0
        shifts[:, 1] = -3.0
        moved = apply_deformation_field(frames, shifts, interpolation=interpolation)
    # (away from the pixels sampled exactly on an edge, which rounding of the
    # spline's weights may put on either side of it)
    torch.testing.assert_close(moved[:, :-3, 4:], frames[:, 2:-1, 1:-3])
    assert (moved[:, -2:, :] == 0).all()
    assert (moved[:, :, :3] == 0).all()


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_single_frame(device):
    frames, shifts = _inputs(1, 21, 26, 3, 3)
    frames, shifts = frames.to(device), shifts.to(device)
    with use_backend("mojo"):
        batched, batched_sum = apply_deformation_field(frames, shifts, output="both")
        single, single_sum = apply_deformation_field(
            frames[0], shifts[0], output="both"
        )
    assert single.shape == (21, 26)
    torch.testing.assert_close(single, batched[0])
    torch.testing.assert_close(single_sum, batched_sum)


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_no_frames(device):
    frames = torch.zeros((0, 8, 9), device=device)
    shifts = torch.zeros((0, 2, 2, 2), device=device)
    with use_backend("mojo"):
        out, total = apply_deformation_field(frames, shifts, output="both")
    assert out.shape == (0, 8, 9)
    assert (total == 0).all() and total.shape == (8, 9)


@pytest.mark.parametrize("backend", ["torch", "auto"])
@pytest.mark.parametrize("output", ["frames", "sum", "both"])
def test_no_frames_on_every_backend(backend, output):
    frames = torch.zeros((0, 8, 9), requires_grad=True)
    shifts = torch.zeros((0, 2, 2, 2), requires_grad=True)
    with use_backend(backend):
        result = apply_deformation_field(frames, shifts, output=output)
    for tensor in result if output == "both" else (result,):
        assert tensor.shape in ((0, 8, 9), (8, 9))
        assert (tensor == 0).all()
        tensor.sum().backward(retain_graph=True)
    assert shifts.grad.shape == shifts.shape


# ---------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------

# Large enough for several CPU workers: one frame is cut into bands of rows, as
# many frames as workers are dealt out whole.
LARGE_CASES = [(1, 530, 611, 4, 5), (12, 256, 270, 3, 6)]


def _away_from_kinks(shifts, spline, image_shape, interpolation, margin=1e-3):
    """`_away_from_edges`, and for bilinear sampling from its kinks too."""
    keep = _away_from_edges(shifts, spline, image_shape, margin)
    if interpolation == "bilinear":
        h, w = image_shape
        field = dense_shift_field(shifts.double(), image_shape, spline)
        y = torch.arange(h, dtype=torch.float64)[:, None] + field[:, 0]
        x = torch.arange(w, dtype=torch.float64)[None, :] + field[:, 1]
        for position in (y, x):
            keep &= (position - position.round()).abs() > margin
    return keep


def _gradients(frames, shifts, cotangents, wrt, **kwargs):
    """Gradients of ``<frames out, c> + <sum, c_sum>`` for the inputs in ``wrt``."""
    frames = frames.detach().clone().requires_grad_("frames" in wrt)
    shifts = shifts.detach().clone().requires_grad_("shifts" in wrt)
    out, total = apply_deformation_field(frames, shifts, output="both", **kwargs)
    loss = 0.0
    if cotangents[0] is not None:
        loss = loss + (out * cotangents[0].to(out)).sum()
    if cotangents[1] is not None:
        loss = loss + (total * cotangents[1].to(total)).sum()
    loss.backward()
    return frames.grad, shifts.grad


def _assert_gradient_close(actual, expected, rtol=1e-4):
    """Close relative to the gradient's largest entry (single ones may cancel)."""
    assert actual.shape == expected.shape
    error = (actual.detach().cpu().double() - expected).abs().max()
    assert error <= rtol * expected.abs().max(), (error, expected.abs().max())


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("spline", SPLINES)
@pytest.mark.parametrize("case", CASES + LARGE_CASES, ids=str)
def test_mojo_gradients_match_torch(device, spline, interpolation, case):
    """Against the torch path's autograd in float64."""
    frames, shifts = _inputs(*case)
    kwargs = {"spline": spline, "interpolation": interpolation}
    shape = frames.shape[-2:]
    keep = _away_from_kinks(shifts, spline, shape, interpolation)
    cotangent = torch.randn(frames.shape, generator=torch.Generator().manual_seed(1))
    cotangents = (cotangent * keep, None)
    with use_backend("torch"):
        expected = _gradients(
            frames.double(), shifts.double(), cotangents, ("frames", "shifts"), **kwargs
        )
    with use_backend("mojo"):
        actual = _gradients(
            frames.to(device),
            shifts.to(device),
            cotangents,
            ("frames", "shifts"),
            **kwargs,
        )
    _assert_gradient_close(actual[0], expected[0])
    _assert_gradient_close(actual[1], expected[1])


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("wrt", [("frames",), ("shifts",), ("frames", "shifts")])
@pytest.mark.parametrize("output", ["frames", "sum", "both"])
def test_mojo_gradients_per_input_and_output(device, wrt, output):
    frames, shifts = _inputs(3, 61, 77, 4, 5)
    keep = _away_from_edges(shifts, "catmull_rom", (61, 77))
    generator = torch.Generator().manual_seed(1)
    out = torch.randn(frames.shape, generator=generator) * keep
    total = torch.randn(frames.shape[1:], generator=generator) * keep.all(0)
    cotangents = (
        out if output != "sum" else None,
        total if output != "frames" else None,
    )
    with use_backend("torch"):
        expected = _gradients(frames.double(), shifts.double(), cotangents, wrt)
    with use_backend("mojo"):
        actual = _gradients(frames.to(device), shifts.to(device), cotangents, wrt)
    for name, a, e in zip(("frames", "shifts"), actual, expected, strict=True):
        assert (a is not None) == (name in wrt)
        if a is not None:
            _assert_gradient_close(a, e)


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("spline", SPLINES)
def test_mojo_gradcheck(device, spline):
    """Against finite differences of the kernels' own forward pass.

    The kernels are float32, so the steps are large: the window keeps the
    samples on the frame's edges, where a step jumps, out of the result.
    """
    frames, shifts = _inputs(2, 9, 11, 3, 4, amplitude=0.4)
    window = torch.zeros((9, 11), dtype=torch.float64)
    window[2:-2, 2:-2] = 1.0

    def fn(frames, shifts):
        out, total = apply_deformation_field(
            frames.float().to(device),
            shifts.float().to(device),
            spline=spline,
            output="both",
        )
        return out.cpu().double() * window, total.cpu().double() * window

    with use_backend("mojo"):
        assert torch.autograd.gradcheck(
            fn,
            (frames.double().requires_grad_(), shifts.double().requires_grad_()),
            eps=2e-3,
            atol=1e-2,
            rtol=1e-2,
            nondet_tol=1e-5,
        )


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_mojo_gradient_of_a_single_frame(device):
    frames, shifts = _inputs(1, 21, 26, 3, 3)
    grads = []
    for index in (slice(None), 0):
        f = frames[index].to(device).requires_grad_()
        s = shifts[index].to(device).requires_grad_()
        with use_backend("mojo"):
            apply_deformation_field(f, s).pow(2).sum().backward()
        grads.append((f.grad, s.grad))
    torch.testing.assert_close(grads[0][0][0], grads[1][0])
    torch.testing.assert_close(grads[0][1][0], grads[1][1])


@requires_mojo
def test_cpu_gradients_are_deterministic():
    frames, shifts = _inputs(*LARGE_CASES[0])
    cotangents = (torch.ones_like(frames), None)
    with use_backend("mojo"):
        runs = [
            _gradients(frames, shifts, cotangents, ("frames", "shifts"))
            for _ in range(3)
        ]
    for run in runs[1:]:
        assert torch.equal(run[0], runs[0][0]) and torch.equal(run[1], runs[0][1])


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("wrt", ["frames", "shifts"])
def test_mojo_double_backward_raises(device, wrt):
    frames, shifts = _inputs(1, 12, 13, 3, 3)
    inputs = {"frames": frames.to(device), "shifts": shifts.to(device)}
    x = inputs[wrt].requires_grad_()
    with use_backend("mojo"):
        loss = apply_deformation_field(**_named(inputs)).pow(2).sum()
        (grad,) = torch.autograd.grad(loss, x, create_graph=True)
        with pytest.raises(RuntimeError, match="differentiable only once"):
            grad.sum().backward()


def _named(inputs):
    return {"image": inputs["frames"], "shifts": inputs["shifts"]}


@requires_mojo
def test_mojo_saves_nothing_per_pixel():
    frames, shifts = _inputs(3, 64, 65, 3, 4)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: saved.append(t.numel()), lambda t: t
    ):
        with use_backend("mojo"):
            apply_deformation_field(frames, shifts.requires_grad_())
    # the frames, the shifts and the (h, nh) y weights
    assert sum(saved) == frames.numel() + shifts.numel() + 64 * 3


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_gradients_stay_on_mojo_without_a_warning(device, monkeypatch, recwarn):
    from torch_image_interpolation import deformation

    monkeypatch.setattr(deformation, "_apply_torch", None)
    frames, shifts = _inputs(1, 8, 8, 2, 2)
    shifts = shifts.to(device).requires_grad_()
    apply_deformation_field(frames.to(device), shifts).sum().backward()
    assert shifts.grad is not None
    assert not [w for w in recwarn if issubclass(w.category, tii.MojoFallbackWarning)]


@requires_mojo
def test_unsupported_input_warns_in_auto_and_raises_in_mojo():
    frames, shifts = (x.double() for x in _inputs(1, 8, 8, 2, 2))
    with pytest.warns(tii.MojoSlowCallWarning, match="float64"):
        apply_deformation_field(frames, shifts)
    with use_backend("mojo"), pytest.raises(RuntimeError, match="float64"):
        apply_deformation_field(frames, shifts)


@pytest.mark.parametrize("device", [MOJO.param("cuda"), MOJO.param("mps")])
def test_deterministic_flag_refuses_the_gpu_gradient(device):
    frames, shifts = _inputs(1, 8, 8, 2, 2)
    frames, shifts = frames.to(device), shifts.to(device).requires_grad_()
    with use_backend("mojo"), deterministic_algorithms():
        with pytest.raises(RuntimeError, match="not deterministic"):
            apply_deformation_field(frames, shifts)
        apply_deformation_field(frames, shifts.detach())


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_auto_uses_mojo_without_gradients(device, monkeypatch):
    from torch_image_interpolation import deformation

    calls = []
    monkeypatch.setattr(
        deformation,
        "_apply_torch",
        lambda *args: calls.append(args) or (None, None),
    )
    frames, shifts = _inputs(1, 8, 8, 2, 2)
    apply_deformation_field(frames.to(device), shifts.to(device))
    assert not calls


@pytest.mark.parametrize("device", [MOJO.param("cuda"), MOJO.param("mps")])
def test_gpu_falls_back_for_a_very_fine_field(device):
    frames, shifts = _inputs(1, 12, 300, 2, 200, amplitude=0.5)
    with use_backend("torch"):
        expected = apply_deformation_field(frames, shifts, interpolation="bilinear")
    with use_backend("mojo"), pytest.raises(RuntimeError, match="control points"):
        apply_deformation_field(frames.to(device), shifts.to(device))
    with pytest.warns(tii.MojoSlowCallWarning, match="control points"):
        actual = apply_deformation_field(
            frames.to(device), shifts.to(device), interpolation="bilinear"
        )
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    ("frames_shape", "shifts_shape", "kwargs", "match"),
    [
        ((2, 8, 8), (3, 2, 2, 2), {}, "shifts should have shape"),
        ((2, 8, 8), (2, 3, 2, 2), {}, "shifts should have shape"),
        ((8, 8), (1, 2, 2, 2), {}, r"shifts should have shape \(2, nh, nw\)"),
        ((8,), (2, 2, 2), {}, "image should have shape"),
        ((2, 8, 8), (2, 2, 2, 2), {"spline": "linear"}, "spline must be"),
        ((2, 8, 8), (2, 2, 2, 2), {"interpolation": "nearest"}, "interpolation"),
        ((2, 8, 8), (2, 2, 2, 2), {"output": "mean"}, "output must be"),
    ],
)
def test_invalid_arguments(frames_shape, shifts_shape, kwargs, match):
    with pytest.raises(ValueError, match=match):
        apply_deformation_field(
            torch.zeros(frames_shape), torch.zeros(shifts_shape), **kwargs
        )


def test_exported():
    assert tii.apply_deformation_field is apply_deformation_field
