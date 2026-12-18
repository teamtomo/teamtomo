"""Sampling and insertion against their definitions, on both backends.

The other modules compare the Mojo kernels with the reference backend; these pin
what both must compute. A sample is the sum of its neighbouring pixels, each
weighed by the interpolation kernel along every axis, with indices past the
edge clamped to it, and zero out of bounds. An insertion spreads a value over
the same neighbours with the same weights, and drops it out of bounds.
"""

import math

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    SAMPLE,
    SAMPLE_MODES,
    SHAPES,
    inside_coords,
    random_image,
    requires_mojo,
    spilling_coords,
)

from torch_image_interpolation import (
    insert_into_image_1d,
    insert_into_image_2d,
    sample_image_1d,
    sample_image_2d,
    use_backend,
)

BACKENDS = ["reference", pytest.param("mojo", marks=requires_mojo)]

KEYS_A = -0.75  # torch's bicubic; Catmull-Rom would be -0.5


def _keys(t, a=KEYS_A):
    """Keys' cubic convolution kernel."""
    t = abs(t)
    if t <= 1:
        return (a + 2) * t**3 - (a + 3) * t**2 + 1
    if t < 2:
        return a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a
    return 0.0


def _taps(mode, x):
    """The (index, weight) pairs of the interpolation kernel along one axis."""
    f = math.floor(x)
    if mode == "nearest":
        return [(round(x), 1.0)]
    if mode in ("linear", "bilinear", "trilinear"):
        return [(f, 1 - (x - f)), (f + 1, x - f)]
    return [(f + k, _keys(x - (f + k))) for k in (-1, 0, 1, 2)]


def _sample_by_definition(image, point, mode):
    """One sample of a single-channel image at the coordinates ``point``."""
    shape = image.shape
    if any(not 0 <= p <= n - 1 for p, n in zip(point, shape, strict=True)):
        return 0.0
    axes = [_taps(mode, p) for p, n in zip(point, shape, strict=True)]
    total = 0.0
    for taps in _product(axes):
        index = tuple(
            min(max(i, 0), n - 1) for (i, _), n in zip(taps, shape, strict=True)
        )
        total += math.prod(w for _, w in taps) * image[index].item()
    return total


def _product(axes):
    if not axes:
        yield ()
        return
    for tap in axes[0]:
        for rest in _product(axes[1:]):
            yield (tap, *rest)


def _points(coords, ndim):
    return [tuple(c) for c in coords.reshape(-1, ndim).tolist()]


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_samples_are_their_definition(backend, ndim):
    """Inside the image, on its edges and out of bounds, in every mode."""
    image = random_image(ndim)
    coords = spilling_coords(ndim, n=(60,), spill=0.2)
    for mode in SAMPLE_MODES[ndim]:
        with use_backend(backend):
            samples = SAMPLE[ndim](image, coords, interpolation=mode)
        expected = torch.tensor(
            [_sample_by_definition(image, p, mode) for p in _points(coords, ndim)]
        )
        assert torch.allclose(samples.reshape(-1), expected, atol=1e-5), mode


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_integer_coordinates_read_the_pixel(backend, ndim):
    """In every mode, the first and last pixel of each axis included."""
    image = random_image(ndim)
    g = torch.Generator().manual_seed(3)
    extents = torch.tensor(SHAPES[ndim])
    coords = (torch.rand((40, ndim), generator=g) * extents).floor()
    coords[0], coords[1] = 0, extents - 1
    expected = image[tuple(coords.long().T)]
    coords = coords.squeeze(-1) if ndim == 1 else coords
    for mode in SAMPLE_MODES[ndim]:
        with use_backend(backend):
            samples = SAMPLE[ndim](image, coords, interpolation=mode)
        assert torch.allclose(samples, expected, atol=1e-5), mode


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "sample, cubic", [(sample_image_1d, "cubic"), (sample_image_2d, "bicubic")]
)
def test_cubic_is_keys_kernel_with_a_of_minus_three_quarters(backend, sample, cubic):
    """Halfway between pixels the four taps weigh -3/32, 19/32, 19/32, -3/32.

    Catmull-Rom (torch-fourier-slice's cubic) would give -1/16, 9/16, ...
    """
    ndim = 1 if sample is sample_image_1d else 2
    image = torch.zeros(SHAPES[ndim])
    image[(3,) * ndim] = 1.0
    x = torch.tensor([1.5, 2.5, 3.5, 4.5])
    coords = x if ndim == 1 else torch.stack([torch.full_like(x, 3.0), x], dim=-1)
    with use_backend(backend):
        samples = sample(image, coords, interpolation=cubic)
    assert torch.allclose(samples, torch.tensor([-3, 19, 19, -3]) / 32, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_each_channel_is_sampled_on_its_own(backend, ndim, dtype):
    """``(..., c)`` samples of a ``(c, ...)`` image, as one channel at a time."""
    image = random_image(ndim, dtype, channels=3)
    coords = inside_coords(ndim, n=(6, 7))
    for mode in SAMPLE_MODES[ndim]:
        with use_backend(backend):
            samples = SAMPLE[ndim](image, coords, interpolation=mode)
            per_channel = [
                SAMPLE[ndim](channel, coords, interpolation=mode) for channel in image
            ]
        assert samples.shape == (6, 7, 3) and samples.dtype == dtype
        assert torch.allclose(samples, torch.stack(per_channel, dim=-1)), mode


# ---------------------------------------------------------------------------
# insertion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_insertion_spreads_each_value_like_sampling_weighs_it(backend, ndim):
    """A value lands on its neighbours with the sampling weights; the weight
    image gets the weights themselves. A value out of bounds is dropped whole,
    even where some of its neighbours are in the image."""
    shape = SHAPES[ndim]
    coords = spilling_coords(ndim, n=(30,), spill=0.2)
    values = torch.linspace(1, 2, 30)
    for mode in INSERT_MODES[ndim]:
        expected_image = torch.zeros(shape, dtype=torch.float64)
        expected_weights = torch.zeros(shape, dtype=torch.float64)
        for value, point in zip(values.tolist(), _points(coords, ndim), strict=True):
            if any(not 0 <= p <= n - 1 for p, n in zip(point, shape, strict=True)):
                continue
            for taps in _product([_taps(mode, p) for p in point]):
                index = tuple(i for i, _ in taps)
                weight = math.prod(w for _, w in taps)
                if weight and all(i < n for i, n in zip(index, shape, strict=True)):
                    expected_image[index] += value * weight
                    expected_weights[index] += weight
        with use_backend(backend):
            image, weights = INSERT[ndim](
                values, coords, torch.zeros(shape), interpolation=mode
            )
        assert torch.allclose(image.double(), expected_image, atol=1e-5), mode
        assert torch.allclose(weights.double(), expected_weights, atol=1e-5), mode


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_insertion_splits_a_value_between_two_pixels(backend):
    with use_backend(backend):
        image, weights = insert_into_image_1d(
            torch.tensor([1.0]), torch.tensor([14.28]), torch.zeros(28)
        )
    expected = torch.zeros(28)
    expected[14], expected[15] = 0.72, 0.28
    assert torch.allclose(image, expected) and torch.allclose(weights, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_insertion_is_the_adjoint_of_sampling(backend, ndim):
    """<insert(v, c), f> == <v, sample(f, c)> for any image f."""
    coords = spilling_coords(ndim, n=(40,))
    values = random_image(1, shape=(40,), seed=4)
    test_image = random_image(ndim, seed=5)
    for sample_mode, insert_mode in zip(
        SAMPLE_MODES[ndim][:2], INSERT_MODES[ndim], strict=True
    ):
        with use_backend(backend):
            inserted, _ = INSERT[ndim](
                values, coords, torch.zeros(SHAPES[ndim]), interpolation=insert_mode
            )
            sampled = SAMPLE[ndim](test_image, coords, interpolation=sample_mode)
        lhs, rhs = (inserted * test_image).sum(), (values * sampled).sum()
        assert torch.isclose(lhs, rhs, rtol=1e-5, atol=1e-5), insert_mode


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_each_channel_is_inserted_on_its_own(backend, ndim, dtype):
    """``(..., c)`` values into a ``(c, ...)`` image; one weight image for all."""
    coords = inside_coords(ndim, n=(6, 7))
    values = random_image(3, dtype, shape=(6, 7, 3))
    for mode in INSERT_MODES[ndim]:
        with use_backend(backend):
            image, weights = INSERT[ndim](
                values,
                coords,
                torch.zeros((3, *SHAPES[ndim]), dtype=dtype),
                interpolation=mode,
            )
            per_channel = [
                INSERT[ndim](
                    values[..., c],
                    coords,
                    torch.zeros(SHAPES[ndim], dtype=dtype),
                    interpolation=mode,
                )
                for c in range(3)
            ]
        assert image.dtype == dtype and weights.shape == SHAPES[ndim]
        assert torch.allclose(image, torch.stack([i for i, _ in per_channel]))
        assert torch.allclose(weights, per_channel[0][1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_insertion_accumulates_into_the_image_and_weights_given(backend):
    """They are updated in place, so that repeated calls keep a running sum."""
    image, weights = torch.zeros(SHAPES[2]), torch.zeros(SHAPES[2])
    coords = inside_coords(2, n=(30,))
    values = torch.ones(30)
    with use_backend(backend):
        out, w = insert_into_image_2d(values, coords, image, weights=weights)
        once_image, once_weights = out.clone(), w.clone()
        out2, w2 = insert_into_image_2d(values, coords, out, weights=w)
    assert out2.data_ptr() == image.data_ptr() and w2.data_ptr() == weights.data_ptr()
    assert torch.allclose(out2, 2 * once_image)
    assert torch.allclose(w2, 2 * once_weights)
    assert torch.allclose(w2.sum(), torch.tensor(60.0))


# auto: float64 and complex128 are the reference backend's alone
@pytest.mark.parametrize("backend", ["reference", "auto"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
def test_insertion_keeps_the_dtypes_of_image_and_weights(backend, ndim, dtype):
    coords = inside_coords(ndim, n=(3, 4))
    for mode in INSERT_MODES[ndim]:
        with use_backend(backend):
            image, weights = INSERT[ndim](
                random_image(ndim, dtype, shape=(3, 4), seed=2),
                coords,
                torch.zeros(SHAPES[ndim], dtype=dtype),
                torch.zeros(SHAPES[ndim], dtype=torch.float64),
                interpolation=mode,
            )
        assert image.dtype == dtype and weights.dtype == torch.float64, mode


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_values_of_another_dtype_than_the_image_raise(backend, ndim):
    coords = inside_coords(ndim, n=(3,))
    with use_backend(backend), pytest.raises(ValueError, match="dtype"):
        INSERT[ndim](
            torch.ones(3, dtype=torch.complex128),
            coords,
            torch.zeros(SHAPES[ndim], dtype=torch.complex64),
        )


# ---------------------------------------------------------------------------
# gradients: those of the reference backend are the derivatives of its forward,
# checked by finite differences in float64. The Mojo kernels take float32
# only; their gradients are compared with these in test_backend_agreement.
# ---------------------------------------------------------------------------


def _off_the_integers(ndim, n):
    """Coordinates whose fractional parts are in [0.1, 0.4): the gradient is
    undefined at the integers, where the interpolation has a kink."""
    return inside_coords(ndim, n=(n,), seed=6).double()


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_sample_gradients_are_derivatives(ndim):
    image = random_image(ndim, torch.float64).requires_grad_(True)
    coords = _off_the_integers(ndim, 7).requires_grad_(True)
    for mode in SAMPLE_MODES[ndim][1:]:  # nearest is constant between pixels
        with use_backend("reference"):
            assert torch.autograd.gradcheck(
                lambda i, c, mode=mode: SAMPLE[ndim](i, c, interpolation=mode),
                (image, coords),
                eps=1e-6,
                atol=1e-8,
            ), mode


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_insertion_gradients_are_derivatives(ndim):
    values = torch.linspace(1, 2, 7, dtype=torch.float64).requires_grad_(True)
    coords = _off_the_integers(ndim, 7).requires_grad_(True)

    def insert(v, c):
        image = torch.zeros(SHAPES[ndim], dtype=torch.float64)
        weights = torch.zeros(SHAPES[ndim], dtype=torch.float64)
        return INSERT[ndim](v, c, image, weights, interpolation=INSERT_MODES[ndim][1])

    # insertion takes its coordinates in float32 whatever their dtype: a step
    # of 1e-6 would measure their rounding. The weights are linear between the
    # integers, which are at least 0.1 away, so a large step is exact.
    with use_backend("reference"):
        assert torch.autograd.gradcheck(insert, (values, coords), eps=1e-2, atol=1e-4)
