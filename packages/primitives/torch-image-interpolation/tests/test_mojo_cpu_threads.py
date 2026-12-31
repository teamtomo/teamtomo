"""How the Mojo CPU kernels share a call between threads.

torch.set_num_threads() governs them, small launches stay on the calling
thread, the multi-threaded scatter agrees with the serial one, and the
result depends on neither the thread count nor the run.
"""

import time

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    NONFINITE,
    SAMPLE,
    SAMPLE_MODES,
    bitwise_repeatable,
    deterministic_algorithms,
    requires_mojo,
    spoil,
)

from torch_image_interpolation import (
    insert_into_image_3d,
    sample_image_3d,
    use_backend,
)
from torch_image_interpolation._mojo_backend import _layouts, _ops

pytestmark = requires_mojo


@pytest.fixture
def num_threads():
    """Set torch's intra-op thread count for one test."""
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


needs_two_threads = pytest.mark.skipif(
    torch.get_num_threads() < 2, reason="needs two torch threads"
)


# ---------------------------------------------------------------------------
# The multi-threaded CPU scatter. It is only used for targets too large to
# stay in cache (image + weights > 16 MiB) -- into a small image the serial
# loop is faster -- so these tests need big images to reach it.
# ---------------------------------------------------------------------------


_BIG = {1: (2_300_000,), 2: (1500, 1500), 3: (130, 130, 130)}  # > 2**21 voxels


_N_BIG = 75_000  # several workers' worth of samples


def _big_coords(ndim, n=_N_BIG, seed=1):
    """Random coordinates over a `_BIG` image, a few outside, none on a .5 tie."""
    g = torch.Generator().manual_seed(seed)
    extents = torch.tensor(_BIG[ndim], dtype=torch.float32) - 1
    c = torch.rand((n, ndim), generator=g) * (extents * 1.1) - extents * 0.05
    c = c.floor() + 0.1 + 0.3 * (c - c.floor())
    return c.squeeze(-1) if ndim == 1 else c


@needs_two_threads
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", [None, *NONFINITE])
def test_partitioned_insert_matches_torch(ndim, bad):
    """... also with NaN / inf coordinates, which used to index the slab
    histogram out of bounds."""
    coords = _big_coords(ndim)
    if bad is not None:
        coords, _, _ = spoil(coords, ndim, bad)
    values = torch.randn(_N_BIG, generator=torch.Generator().manual_seed(2))
    for mode in INSERT_MODES[ndim]:
        results = {}
        for backend in ("reference", "mojo"):
            with use_backend(backend):
                results[backend] = INSERT[ndim](
                    values, coords, torch.zeros(_BIG[ndim]), interpolation=mode
                )
        for ref, out in zip(results["reference"], results["mojo"], strict=True):
            assert torch.allclose(ref, out, rtol=1e-4, atol=1e-5), mode


@needs_two_threads
@pytest.mark.parametrize(
    ("ndim", "bad"),
    [(1, None), (2, None), (3, None), *zip((2, 1, 3), NONFINITE, strict=True)],
)
def test_partitioned_image_gradient_matches_serial(num_threads, ndim, bad):
    """The image gradient of a sample is the same from the multi-threaded
    scatter as from the single-threaded one. The image is complex, so that each
    write to a voxel is two floats.

    With a NaN coordinate this aborted the process for bicubic. The reference
    is the single-threaded kernel (itself compared with torch on small images
    elsewhere) at the same coordinates with -1 in place of the bad values:
    torch's grid_sample is no reference on images this large, its normalised
    float32 coordinates are off by a good fraction of a voxel.
    """
    coords = outside = _big_coords(ndim)
    if bad is not None:
        coords, outside, _ = spoil(coords, ndim, bad)
    weight = torch.randn(_N_BIG, generator=torch.Generator().manual_seed(2))
    g = torch.Generator().manual_seed(3)
    image = torch.complex(torch.randn(_BIG[ndim], generator=g), torch.zeros(_BIG[ndim]))

    def grads(crd, mode):
        img = image.clone().requires_grad_(True)
        crd = crd.clone().requires_grad_(True)
        with use_backend("mojo"):
            out = SAMPLE[ndim](img, crd, interpolation=mode)
        (out.real * weight + 2 * out.imag).sum().backward()
        return img.grad, crd.grad

    all_threads = torch.get_num_threads()
    for mode in SAMPLE_MODES[ndim]:
        g_image, g_coords = grads(coords, mode)
        num_threads(1)
        ref_image, ref_coords = grads(outside, mode)
        num_threads(all_threads)
        assert ref_image.abs().sum() > 0
        assert torch.allclose(g_image, ref_image, rtol=1e-4, atol=1e-5), mode
        assert torch.allclose(g_coords, ref_coords, rtol=1e-4, atol=1e-5), mode


def test_cpu_scatter_is_bitwise_repeatable():
    """The claim the dispatch relies on: the CPU scatter adds in a fixed order,
    so it needs no fallback under the deterministic flag. Checked on the
    multi-threaded (slab-partitioned) path, see `_BIG`."""
    coords = _big_coords(3, n=300_000)  # ~1 sample per voxel: sums of several terms
    values = torch.randn(coords.shape[0], generator=torch.Generator().manual_seed(1))

    def insert(mode):
        image = torch.zeros(_BIG[3])
        return insert_into_image_3d(values, coords, image, interpolation=mode)[0]

    def image_gradient():
        image = torch.zeros(_BIG[3], dtype=torch.complex64, requires_grad=True)
        (sample_image_3d(image, coords).real * values).sum().backward()
        return image.grad

    with use_backend("mojo"), deterministic_algorithms():
        assert bitwise_repeatable(lambda: insert("nearest"))
        assert bitwise_repeatable(lambda: insert("trilinear"))
        assert bitwise_repeatable(image_gradient)


# ---------------------------------------------------------------------------
# thread counts: torch's governs, and small launches stay serial
# ---------------------------------------------------------------------------


def _cpu_time_split(fn, seconds=0.25):
    """CPU seconds spent in `fn()` calls: (by the calling thread, by all others)."""
    fn()
    time.sleep(0.05)  # let pool workers woken by earlier launches go back to sleep
    process, thread = time.process_time(), time.thread_time()
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        fn()
    thread = time.thread_time() - thread
    return thread, time.process_time() - process - thread


def _threading_workloads(n, shape=_BIG[3]):
    g = torch.Generator().manual_seed(0)
    volume = torch.rand(shape, generator=g)
    coords = torch.rand(n, 3, generator=g) * (shape[0] - 1)
    values = torch.rand(n, generator=g)
    target, weights = torch.zeros(shape), torch.zeros(shape)
    complex_volume = torch.complex(volume, volume)
    cotangent = torch.complex(values, values)

    def image_gradient():
        # the backward kernel itself: through autograd, torch's own (threaded)
        # operators around it would be measured too
        _ops.sample_backward(
            complex_volume,
            coords,
            cotangent,
            ndim=3,
            interp=1,  # linear
            need_grad_image=True,
            need_grad_coords=False,
        )

    return {
        "sample": lambda: sample_image_3d(volume, coords),
        "insert": lambda: insert_into_image_3d(values, coords, target, weights),
        "image_gradient": image_gradient,
    }


_WORKLOADS = ["sample", "insert", "image_gradient"]


# small enough that torch's own operators on it (zero fills) stay single-threaded
_SMALL_VOLUME = (24, 24, 24)


@pytest.mark.parametrize("workload", _WORKLOADS)
def test_one_torch_thread_means_one_thread(num_threads, workload):
    """With torch.set_num_threads(1) the kernels used to keep ~4 cores busy."""
    num_threads(1)
    fn = _threading_workloads(400_000)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others < 0.2 * own, (own, others)


@pytest.mark.parametrize("workload", _WORKLOADS)
def test_small_launches_stay_on_the_calling_thread(workload):
    """A few thousand samples are not worth waking the thread pool for: 12
    processes doing so on 12 cores ran ~9x slower than serial ones."""
    fn = _threading_workloads(3000, shape=_SMALL_VOLUME)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others < 0.2 * own, (own, others)


@needs_two_threads
@pytest.mark.parametrize("workload", ["sample", "insert"])
def test_large_launches_use_the_thread_pool(workload):
    # (not the image gradient: it allocates a zero-filled volume, which torch
    # itself does on many threads -- the check could pass without Mojo's pool)
    fn = _threading_workloads(400_000)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others > own, (own, others)


@pytest.mark.parametrize("workload", ["insert", "image_gradient"])
def test_scatter_into_a_cached_image_stays_serial(workload):
    """Into an image that fits in cache the serial loop beats the partitioned
    scatter (measured 1.3-2x for 2-8 workers), so it is used for this `n`."""
    fn = _threading_workloads(400_000, shape=_SMALL_VOLUME)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others < 0.2 * own, (own, others)


def test_kernel_params_carry_torch_thread_count(num_threads):
    image, coords = torch.zeros(4, 4), torch.zeros(3, 2)
    for threads in (1, 2, 3):
        num_threads(threads)
        layout = _layouts.layout_of(2, coords, image)
        assert _ops._params(image, coords, 2, 1, layout).threads == threads


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("threads", [2, 5])
def test_results_do_not_depend_on_thread_count(num_threads, ndim, threads):
    """Two-worker and several-worker launches of the same problem."""
    coords = _big_coords(ndim)
    values = torch.randn(_N_BIG, generator=torch.Generator().manual_seed(3))
    g = torch.Generator().manual_seed(4)
    image = torch.complex(torch.randn(_BIG[ndim], generator=g), torch.zeros(_BIG[ndim]))

    def run():
        results = []
        for mode in SAMPLE_MODES[ndim]:
            img = image.clone().requires_grad_(True)
            out = SAMPLE[ndim](img, coords, interpolation=mode)
            (out.real * values).sum().backward()
            results += [out.detach(), img.grad]
        for mode in INSERT_MODES[ndim]:
            target = torch.zeros(_BIG[ndim])
            results += INSERT[ndim](values, coords, target, interpolation=mode)
        return results

    with use_backend("mojo"):
        reference = run()  # at the default thread count
        num_threads(threads)
        for ref, out in zip(reference, run(), strict=True):
            assert torch.allclose(ref, out, rtol=1e-4, atol=1e-5)
