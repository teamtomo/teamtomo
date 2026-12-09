"""Coordinates at the edges of the arithmetic: NaN / inf, .5 ties, integers.

Where the backends differ on purpose, the difference is pinned, so that a
change is noticed.
"""

import math
import sys

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    NONFINITE,
    SAMPLE,
    SAMPLE_MODES,
    SHAPES,
    TORCH_DEVICES,
    assert_same,
    inside_coords,
    ramp,
    random_image,
    requires_mojo,
    spoil,
)

from torch_image_interpolation import (
    insert_into_image_1d,
    sample_image_1d,
    use_backend,
)

pytestmark = requires_mojo


# ---------------------------------------------------------------------------
# NaN / inf coordinates are outside the image: nothing is read or written for
# them. (`x < 0 or x > d - 1` is false for NaN, so they used to pass as inside
# and `Int(floor(NaN))` went into the index math.)
# ---------------------------------------------------------------------------


_N_SERIAL = (40,)


_N_PARALLEL = (300, 250)  # enough samples for the partitioned CPU scatter


@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", NONFINITE)
def test_sample_nonfinite_coordinates(device, ndim, bad):
    image = random_image(ndim, channels=2).to(device)
    coords, outside, mask = (
        t.to(device) for t in spoil(inside_coords(ndim, n=_N_SERIAL), ndim, bad)
    )
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("mojo"):
            out = SAMPLE[ndim](image, coords, interpolation=mode)
            expected = SAMPLE[ndim](image, outside, interpolation=mode)
        # exactly as if the coordinate were anywhere else outside the image
        assert torch.equal(out, expected), mode
        assert torch.count_nonzero(out[mask]) == 0
        with use_backend("torch"):
            ref = SAMPLE[ndim](image, coords, interpolation=mode)
        if mode in ("cubic", "bicubic"):
            # Known difference: grid_sample's bicubic propagates the NaN (and
            # turns inf into NaN), and the torch path's `samples *= 0` mask
            # cannot clear it. Mojo masks these samples to 0 like any other
            # outside coordinate; the valid samples agree.
            assert ref[mask].isnan().all()
            assert_same(ref[~mask], out[~mask])
        elif (
            sys.platform == "darwin"
            and device == "cpu"
            and math.isnan(bad)
            and mode in ("linear", "bilinear")
        ):
            # The same for a NaN coordinate in macOS's CPU grid_sample, linear
            # and bilinear; elsewhere it returns 0.
            assert ref[mask].isnan().all()
            assert_same(ref[~mask], out[~mask])
        else:
            assert_same(ref, out)


@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", NONFINITE)
@pytest.mark.parametrize("n", [_N_SERIAL, _N_PARALLEL])
def test_insert_nonfinite_coordinates_are_dropped(device, ndim, bad, n):
    """torch drops them; Mojo used to deposit the value at index 0 (nearest) or
    write NaN into image and weights (linear)."""
    coords, _, mask = (t.to(device) for t in spoil(inside_coords(ndim, n=n), ndim, bad))
    values = torch.randn((*n, 2), generator=torch.Generator().manual_seed(2))
    values = values.to(device)
    for mode in INSERT_MODES[ndim]:
        results = {}
        for backend in ("torch", "mojo"):
            image = torch.zeros((2, *SHAPES[ndim]), device=device)
            with use_backend(backend):
                results[backend] = INSERT[ndim](
                    values, coords, image, interpolation=mode
                )
        for ref, out in zip(results["torch"], results["mojo"], strict=True):
            assert torch.isfinite(out).all()
            assert torch.allclose(ref, out, rtol=1e-3, atol=1e-3 * ref.abs().max())
        # the weights hold exactly the samples that were kept
        kept = torch.tensor(float((~mask).sum()))
        assert torch.isclose(results["mojo"][1].sum().cpu(), kept, rtol=1e-4)


@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", NONFINITE)
@pytest.mark.parametrize("n", [_N_SERIAL, _N_PARALLEL])
def test_sample_backward_nonfinite_coordinates(device, ndim, bad, n):
    """A NaN or inf coordinate gets the gradients of a coordinate outside the
    image: zero for the coordinate, and nothing added to the image gradient.

    Bicubic backward over a few thousand samples with one NaN used to abort
    the process on the CPU (the slab index of `Int(floor(NaN)) - 1` wrapped).
    The reference is the torch path at the same coordinates with -1 in place of
    the bad values: at the bad values themselves torch's gradient is NaN for
    bicubic, and its CPU grid_sample backward segfaults for 1D / 2D linear.
    """
    image = random_image(ndim, channels=2).to(device)
    coords, outside, mask = (
        t.to(device) for t in spoil(inside_coords(ndim, n=n), ndim, bad)
    )

    def grads(backend, crd, mode):
        img = image.clone().requires_grad_(True)
        crd = crd.clone().requires_grad_(True)
        with use_backend(backend):
            out = SAMPLE[ndim](img, crd, interpolation=mode)
        (out * ramp(out)).sum().backward()
        return img.grad, crd.grad

    for mode in SAMPLE_MODES[ndim]:
        g_image, g_coords = grads("mojo", coords, mode)
        ref_image, ref_coords = grads("torch", outside, mode)
        assert torch.isfinite(g_image).all() and torch.isfinite(g_coords).all()
        assert torch.count_nonzero(g_coords[mask]) == 0
        scale = ref_image.abs().max()
        assert torch.allclose(g_image, ref_image, rtol=1e-3, atol=1e-3 * scale), mode
        if mode != "nearest":
            scale = ref_coords.abs().max()
            assert torch.allclose(g_coords, ref_coords, rtol=1e-3, atol=1e-3 * scale)


@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", NONFINITE)
def test_insert_backward_nonfinite_coordinates(device, ndim, bad):
    """Dropped samples get zero gradient, as on the torch path."""
    coords, _, mask = (
        t.to(device) for t in spoil(inside_coords(ndim, n=_N_SERIAL), ndim, bad)
    )
    target = random_image(ndim, channels=2, seed=4).to(device)

    def grads(backend, mode):
        values = torch.ones((*_N_SERIAL, 2), device=device, requires_grad=True)
        crd = coords.clone().requires_grad_(True)
        image = torch.zeros((2, *SHAPES[ndim]), device=device)
        with use_backend(backend):
            out, weights = INSERT[ndim](values, crd, image, interpolation=mode)
        ((out * target).sum() + (weights * target[0]).sum()).backward()
        return values.grad, crd.grad

    for mode in INSERT_MODES[ndim]:
        ref_values, ref_coords = grads("torch", mode)
        g_values, g_coords = grads("mojo", mode)
        assert torch.count_nonzero(g_values[mask]) == 0
        assert_same(ref_values, g_values)
        if mode != "nearest":
            assert torch.count_nonzero(g_coords[mask]) == 0
            assert torch.allclose(ref_coords, g_coords, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# nearest: round half to even, exactly, over the whole float32 range
# ---------------------------------------------------------------------------


def _rounding_probes(size):
    """Coordinates where rounding to the nearest integer can go wrong.

    Each is a .5 tie (after an even and after an odd integer), the float32
    values just either side of it, or an integer: near 0, 2**20, 2**22 and
    2**23, where float32's spacing grows to 0.5 and then 1, and the integers
    just past 2**23. All are below `size`.
    """
    probes = []
    for k in (0, 1, 2, 3, 6, 7, 2**20, 2**22 - 2, 2**22 - 1, 2**23 - 6, 2**23 - 5):
        centre = torch.tensor(k + 0.5)  # a tie: to k if k is even, else to k + 1
        probes += [centre, torch.nextafter(centre, centre - 1)]
        probes += [torch.nextafter(centre, centre + 1), torch.tensor(float(k))]
    # float32 holds only integers from 2**23 on; `floor(x + 0.5)` used to send
    # the odd ones to x + 1
    probes += [torch.tensor(float(2**23 + i)) for i in range(6)]
    coords = torch.stack(probes)
    assert coords.max() <= size - 1
    return coords


@pytest.mark.parametrize("device", TORCH_DEVICES)
def test_nearest_rounds_half_to_even_like_torch_round(device):
    size = 2**23 + 8  # 32 MB: the smallest image with odd integer indices >= 2**23
    coords = _rounding_probes(size).to(device)
    expected = torch.round(coords).long()

    # sampling: an image holding its own indices (exact up to 2**24); no torch
    # reference, grid_sample's normalised coordinates are off by voxels out here
    image = torch.arange(size, dtype=torch.float32, device=device)
    with use_backend("mojo"):
        samples = sample_image_1d(image, coords, interpolation="nearest")
    assert torch.equal(samples.long(), expected)

    # insertion: the torch path rounds with torch.round and indexes exactly
    results = {}
    for backend in ("torch", "mojo"):
        with use_backend(backend):
            _, weights = insert_into_image_1d(
                torch.ones_like(coords),
                coords,
                torch.zeros(size, device=device),
                interpolation="nearest",
            )
        results[backend] = weights
    assert torch.equal(results["torch"], results["mojo"])
    assert torch.equal(
        results["mojo"].nonzero().flatten(), torch.unique(expected, sorted=True)
    )


# ---------------------------------------------------------------------------
# known numerical differences between the backends, pinned so that a change
# is noticed (the comparisons elsewhere steer clear of both)
#
# - Nearest sampling at an exact .5 tie (not pinned): Mojo rounds half to even
#   exactly, while grid_sample rounds a normalised float32 coordinate, which
#   need not land on the tie any more. The tests avoid .5 fractions.
# - The coordinate gradient of a linear insertion at an exactly-integer
#   coordinate, below.
# ---------------------------------------------------------------------------


def test_known_difference_insert_coordinate_gradient_at_integer_coordinates():
    """At an integer coordinate torch's floor and ceil corners coincide and their
    weight derivatives (-1 and +1) cancel: gradient 0. Mojo's corners are floor
    and floor + 1, which gives the one-sided (right) derivative there -- the
    limit of the gradient from above. Off the integers the two agree."""
    ramp = torch.arange(8.0) ** 2
    values = torch.tensor([1.0, 2.0, 1.0])
    grads = {}
    for backend in ("torch", "mojo"):
        coords = torch.tensor([3.0, 5.0, 2.5], requires_grad=True)
        with use_backend(backend):
            image, _ = insert_into_image_1d(values, coords, torch.zeros(8))
        (image * ramp).sum().backward()
        grads[backend] = coords.grad
    assert grads["torch"].tolist() == [0.0, 0.0, 5.0]
    # value * (ramp[i + 1] - ramp[i]) at the integers
    assert grads["mojo"].tolist() == [7.0, 22.0, 5.0]
