"""The autograd contract of sampling and insertion, on both backends.

What is saved for backward, what requires grad after a call, which
gradients exist (and which are None), how the in-place insertion is
accounted for, and how many orders of derivative each backend gives. The
values of first-order gradients are compared in test_backend_agreement.
"""

import itertools

import pytest
import torch
import torch.nn.functional as F
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    SHAPES,
    TORCH_DEVICES,
    close,
    inside_coords,
    ramp,
    random_image,
    requires_mojo,
    spilling_coords,
)

from torch_image_interpolation import (
    insert_into_image_2d,
    sample_image_1d,
    sample_image_2d,
    sample_image_3d,
    use_backend,
)

# ---------------------------------------------------------------------------
# memory: what sampling keeps for backward
# ---------------------------------------------------------------------------


@pytest.fixture
def grid_sample_batch_sizes(monkeypatch):
    """Record the batch size of every `grid_sample` input during the test.

    Pins the torch backend: the Mojo kernels don't go through `grid_sample`.
    """
    seen = []
    real = F.grid_sample

    def spy(input, grid, **kwargs):
        seen.append(input.shape[0])
        return real(input, grid, **kwargs)

    monkeypatch.setattr(F, "grid_sample", spy)
    with use_backend("torch"):
        yield seen


@pytest.mark.parametrize("n_samples", [1, 64, 4096])
@pytest.mark.parametrize(
    "sample_fn, image_shape, coordinate_ndim",
    [
        (sample_image_1d, (32,), 0),
        (sample_image_2d, (32, 32), 2),
        (sample_image_3d, (32, 32, 32), 3),
    ],
)
def test_image_is_not_broadcast_over_samples(
    sample_fn, image_shape, coordinate_ndim, n_samples, grid_sample_batch_sizes
):
    """The image must be passed to `grid_sample` once, not once per sample."""
    image = torch.rand(image_shape)
    coordinate_shape = (n_samples,) + ((coordinate_ndim,) if coordinate_ndim else ())
    coordinates = torch.rand(coordinate_shape) * (image_shape[-1] - 1)

    sample_fn(image=image, coordinates=coordinates)

    assert grid_sample_batch_sizes == [1]


@pytest.mark.parametrize(
    "sample_fn, image_shape, coordinate_ndim",
    [
        (sample_image_1d, (16,), 0),
        (sample_image_2d, (16, 16), 2),
        (sample_image_3d, (16, 16, 16), 3),
    ],
)
def test_gradients_flow_to_image_and_coordinates(
    sample_fn, image_shape, coordinate_ndim
):
    """Sampling is differentiable with respect to both image and coordinates."""
    image = torch.rand(image_shape, dtype=torch.float64, requires_grad=True)
    coordinate_shape = (7,) + ((coordinate_ndim,) if coordinate_ndim else ())
    # avoid integer coordinates, the gradient is undefined there
    coordinates = (
        torch.rand(coordinate_shape, dtype=torch.float64) * (image_shape[-1] - 3) + 1.1
    )
    coordinates.requires_grad_(True)

    torch.autograd.gradcheck(
        lambda i, c: sample_fn(image=i, coordinates=c),
        (image, coordinates),
        eps=1e-6,
        atol=1e-8,
    )


@requires_mojo
def test_sample_saves_no_stencil_intermediates():
    """Only image + coordinates are saved for backward (memory is O(image + n))."""
    image = random_image(3, torch.complex64, None).requires_grad_(True)
    coords = spilling_coords(3, n=(1000,)).requires_grad_(True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: saved.append(t.numel()), lambda t: t
    ):
        with use_backend("mojo"):
            sample_image_3d(image, coords)
    # 2 * image (view_as_real) + 3 * n coordinates, and nothing per tap
    assert sum(saved) <= 2 * image.numel() + 3 * coords.shape[0] + 16


# ---------------------------------------------------------------------------
# the in-place insertion: version counters, leaves and views
# ---------------------------------------------------------------------------


@requires_mojo
@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("given_weights", [True, False])
@pytest.mark.parametrize("grad_mode", [torch.enable_grad, torch.no_grad])
def test_untracked_insert_bumps_version_counters_like_torch(
    device, ndim, given_weights, grad_mode
):
    """The kernel writes through raw pointers; autograd must still be told."""
    coords = inside_coords(ndim).to(device)
    values = torch.ones(coords.shape[0], device=device)
    for mode in INSERT_MODES[ndim]:
        versions = {}
        for backend in ("torch", "mojo"):
            image = torch.zeros(SHAPES[ndim], device=device)
            weights = (
                torch.zeros(SHAPES[ndim], device=device) if given_weights else None
            )
            with use_backend(backend), grad_mode():
                out, out_weights = INSERT[ndim](
                    values, coords, image, weights, interpolation=mode
                )
            versions[backend] = (image._version, out._version, out_weights._version)
            if given_weights:
                assert weights._version == out_weights._version
        assert versions["mojo"] == versions["torch"] == (1, 1, 1)


@requires_mojo
@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("stale", ["image", "weights"])
def test_insert_invalidates_graphs_that_saved_its_targets(device, stale):
    """A graph holding the image from before the insertion must not silently
    backpropagate through the inserted values."""
    coords = inside_coords(2).to(device)
    values = torch.ones(coords.shape[0], device=device)

    def fn():
        scale = torch.tensor(2.0, device=device, requires_grad=True)
        image = torch.ones(SHAPES[2], device=device)
        weights = torch.ones(SHAPES[2], device=device)
        loss = ((image if stale == "image" else weights) * scale).sum()
        insert_into_image_2d(values, coords, image, weights)
        loss.backward()
        return scale.grad

    match = "modified by an inplace operation"
    for backend in ("torch", "auto", "mojo"):
        with use_backend(backend), pytest.raises(RuntimeError, match=match):
            fn()


@requires_mojo
def test_insert_under_inference_mode():
    """Inference tensors have no version counter to bump."""
    coords = inside_coords(2)
    with torch.inference_mode(), use_backend("mojo"):
        image, weights = insert_into_image_2d(
            torch.ones(coords.shape[0]), coords, torch.zeros(SHAPES[2])
        )
    assert torch.isclose(weights.sum(), torch.tensor(float(coords.shape[0])))
    assert torch.isclose(image.sum(), weights.sum())


@requires_mojo
@pytest.mark.parametrize("leaf", ["image", "weights"])
def test_insert_into_leaf_that_requires_grad_raises_before_writing(leaf):
    """torch refuses the in-place update up front; Mojo used to run the kernel
    first and let autograd object afterwards, leaving the leaf modified."""
    coords = inside_coords(2)
    values = torch.ones(coords.shape[0])
    for backend in ("torch", "auto"):
        image = torch.zeros(SHAPES[2], requires_grad=leaf == "image")
        weights = torch.zeros(SHAPES[2], requires_grad=leaf == "weights")
        with use_backend(backend), pytest.raises(RuntimeError, match="leaf Variable"):
            insert_into_image_2d(values, coords, image, weights)
        assert torch.count_nonzero(weights) == 0
        if leaf == "image":
            assert torch.count_nonzero(image) == 0
    with use_backend("mojo"), pytest.raises(RuntimeError, match="leaf that requires"):
        insert_into_image_2d(values, coords, image, weights)


@requires_mojo
def test_insert_gradients_through_view_inputs():
    """In-place Functions on views may return one tensor: covers the split path."""
    coords = spilling_coords(2, n=(6, 5))
    values = torch.randn((6, 5, 2))
    grads = {}
    for backend in ("torch", "mojo"):
        stack = (torch.randn(3, 2, *SHAPES[2]) * 0.1).requires_grad_(True)
        image = (stack * 1.0)[1]  # a view of a non-leaf
        weights = torch.zeros(2, *SHAPES[2])[0]  # a view
        vals = values.clone().requires_grad_(True)
        crd = coords.clone().requires_grad_(True)
        assert image._is_view() and weights._is_view()
        with use_backend(backend):
            img, w = insert_into_image_2d(
                vals, crd, image, weights, interpolation="bilinear"
            )
        (
            img.sum() + (w * torch.linspace(0, 1, w.numel()).reshape(w.shape)).sum()
        ).backward()
        grads[backend] = (stack.grad, vals.grad, crd.grad)
    for a, b in zip(grads["torch"], grads["mojo"], strict=True):
        close(a, b, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# what requires grad after an insertion, and which gradients exist
# ---------------------------------------------------------------------------


_REQUIRES_GRAD = [
    dict(zip(("values", "coords", "image", "weights"), flags, strict=True))
    for flags in itertools.product([False, True], repeat=4)
]


def _insert_graph(backend, device, ndim, mode, requires_grad, as_views):
    """Insert with the given inputs in the graph; returns what autograd made of it."""
    n = 12
    coords = (
        inside_coords(ndim, n=(n,)).to(device).requires_grad_(requires_grad["coords"])
    )
    values = torch.linspace(1, 2, n, device=device)
    values = values.requires_grad_(requires_grad["values"])
    shape = (2, *SHAPES[ndim]) if as_views else SHAPES[ndim]
    # non-leaf targets, so that the in-place insertion is legal
    image_leaf = torch.zeros(shape, device=device, requires_grad=requires_grad["image"])
    weights_leaf = torch.zeros(
        shape, device=device, requires_grad=requires_grad["weights"]
    )
    image, weights = image_leaf * 1.0, weights_leaf * 1.0
    if as_views:
        image, weights = image[1], weights[1]
    with use_backend(backend):
        out, out_weights = INSERT[ndim](values, coords, image, weights, mode)
    flags = (out.requires_grad, out_weights.requires_grad)
    versions = (image._version, weights._version)
    loss = (out * ramp(out)).sum() + (out_weights * ramp(out_weights) ** 2).sum()
    if loss.requires_grad:
        loss.backward()
    grads = (values.grad, coords.grad, image_leaf.grad, weights_leaf.grad)
    return flags, versions, grads


@requires_mojo
@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    "requires_grad",
    _REQUIRES_GRAD,
    ids=lambda d: "".join(k[0] if v else "-" for k, v in d.items()),
)
@pytest.mark.parametrize("as_views", [False, True])
def test_insert_autograd_matches_torch(device, ndim, requires_grad, as_views):
    """Same `requires_grad` on the outputs and the same gradients -- or None.

    Mojo used to return zeros for `coordinates.grad` after a nearest insertion
    (torch: None), and weights that require grad whenever any input did.
    """
    for mode in INSERT_MODES[ndim]:
        ref = _insert_graph("torch", device, ndim, mode, requires_grad, as_views)
        out = _insert_graph("mojo", device, ndim, mode, requires_grad, as_views)
        assert out[0] == ref[0], (mode, "requires_grad of (image, weights)")
        assert out[1] == ref[1], (mode, "versions of (image, weights)")
        for name, g_ref, g in zip(
            ("values", "coords", "image", "weights"), ref[2], out[2], strict=True
        ):
            assert (g is None) == (g_ref is None), (mode, name)
            if g is not None:
                scale = g_ref.abs().max().clamp(min=1.0)
                assert torch.allclose(g, g_ref, rtol=1e-3, atol=1e-3 * scale), name


# ---------------------------------------------------------------------------
# higher-order gradients: the Mojo kernels are differentiable once, and say so
# ---------------------------------------------------------------------------


_ONLY_ONCE = "differentiable only once"


@requires_mojo
@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("wrt", ["coords", "image"])
def test_sample_double_backward_raises(device, wrt):
    """Second-order terms used to be dropped without a word (the backward
    kernels' outputs entered the graph as constants). torch raises here too:
    grid_sample's backward has no derivative."""
    for backend, match in (("torch", "not implemented"), ("mojo", _ONLY_ONCE)):
        image = random_image(2).to(device).requires_grad_(True)
        coords = inside_coords(2).to(device).requires_grad_(True)
        with use_backend(backend):
            out = sample_image_2d(image, coords)
        target = coords if wrt == "coords" else image
        (g,) = torch.autograd.grad((out**2).sum(), target, create_graph=True)
        assert g.requires_grad
        # mixed with a term that does have a graph, the missing one would go
        # unnoticed -- unless backpropagating through `g` raises
        loss = (g**2).sum() + (image**2).sum()
        with pytest.raises(RuntimeError, match=match):
            loss.backward()


@requires_mojo
@pytest.mark.parametrize("device", TORCH_DEVICES)
def test_insert_double_backward_raises_on_mojo(device):
    """The torch insertion is twice differentiable; Mojo must not pretend to be."""
    target = random_image(2, seed=3).to(device)

    def penalty(backend):
        values = torch.ones(8, device=device, requires_grad=True)
        coords = inside_coords(2).to(device).requires_grad_(True)
        with use_backend(backend):
            image, _ = insert_into_image_2d(
                values, coords, torch.zeros(SHAPES[2], device=device)
            )
        (g,) = torch.autograd.grad((image * target).sum(), coords, create_graph=True)
        (g**2).sum().backward()
        return values.grad

    assert penalty("torch").abs().sum() > 0  # a real second-order term exists
    with pytest.raises(RuntimeError, match=_ONLY_ONCE):
        penalty("mojo")


@requires_mojo
@pytest.mark.parametrize("device", TORCH_DEVICES)
def test_create_graph_first_order_gradients_are_unchanged(device):
    """`create_graph=True` by itself is fine: only a second pass through raises."""
    image = random_image(2).to(device).requires_grad_(True)
    coords = inside_coords(2).to(device).requires_grad_(True)
    with use_backend("mojo"):
        out = sample_image_2d(image, coords)
    plain = torch.autograd.grad(out.sum(), (image, coords), retain_graph=True)
    graphed = torch.autograd.grad(out.sum(), (image, coords), create_graph=True)
    for a, b in zip(plain, graphed, strict=True):
        assert torch.equal(a, b.detach())


@requires_mojo
@pytest.mark.parametrize("device", TORCH_DEVICES)
def test_second_order_through_the_insertion_output_matches_torch(device):
    """An insertion is linear in its image: a higher-order gradient that only
    passes through that identity (and through the forward output) is exact,
    and is not caught by the guard."""
    coords = inside_coords(2).to(device)

    def second_order(backend):
        base = random_image(2, seed=8).to(device).requires_grad_(True)
        values = torch.linspace(1, 2, 8, device=device).requires_grad_(True)
        with use_backend(backend):
            out, _ = insert_into_image_2d(values, coords, base * 1.0)
        (g,) = torch.autograd.grad((out**3).sum(), base, create_graph=True)
        g.sum().backward()
        return base.grad, values.grad

    for ref, out in zip(second_order("torch"), second_order("mojo"), strict=True):
        assert torch.allclose(ref, out, rtol=1e-4, atol=1e-4)
