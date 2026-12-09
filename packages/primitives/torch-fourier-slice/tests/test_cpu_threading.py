"""How the CPU kernels share a call between threads.

They once gave every call one worker per physical core: ``torch.set_num_threads``
was ignored, and a single-pose 16^3 extraction woke the whole pool (2 ms of CPU
time for 0.01 ms of work). Now a call gets at most ``torch.get_num_threads()``
workers, no more than it has units of work (poses, or rows of the slices), and
one per ``CPU_GRAIN`` pixels of work; with one worker it runs on the calling
thread and wakes nobody.
"""

import time

import pytest
import torch
from _ops import (
    OPS,
    assert_close,
    op_inputs,
    record_kernel_calls,
    requires_mojo,
    run_op,
)

import torch_fourier_slice
from torch_fourier_slice._backend import _loader
from torch_fourier_slice._backend._slice_3d import (
    run_extract_slices_3d,
    run_insert_slices_3d,
    run_slice_3d_pose_grad,
    run_slice_3d_weight_grad,
)
from torch_fourier_slice._backend._validation import KernelParams

pytestmark = requires_mojo

GRAIN = 4096  # CPU_GRAIN in fourier_slice_cpu.mojo
CUBIC_WORK = 8  # CPU_CUBIC_WORK


@pytest.fixture
def torch_threads():
    """Restore torch's thread count after a test that sets it."""
    threads = torch.get_num_threads()
    yield threads
    torch.set_num_threads(threads)


def _params(num_threads: int, interpolation: str = "linear") -> KernelParams:
    return KernelParams(
        oversampling=1.0,
        radius_cutoff_sq=1.0,
        has_shifts_2d=0,
        has_weights=0,
        friedel_double=0,
        skip_redundant=0,
        interp=int(interpolation == "cubic"),
        ewald_curvature=0.0,
        has_shifts_3d=0,
        num_threads=num_threads,
    )


def _workers(
    num_threads: int, units: int, pixels_per_unit: int, interpolation="linear"
):
    return _loader.cpu_kernels().cpu_worker_count(
        _params(num_threads, interpolation), units, pixels_per_unit
    )


def test_kernel_params_carry_torchs_thread_count(torch_threads, monkeypatch):
    """Every op builds its ``KernelParams`` with ``torch.get_num_threads()``."""
    calls = record_kernel_calls(monkeypatch)

    torch.set_num_threads(3)
    for name in OPS:
        tensors, static = op_inputs(name)
        leaves = {
            key: value.clone().requires_grad_(True) for key, value in tensors.items()
        }
        sum(
            o.abs().pow(2).sum()
            for o in run_op(torch_fourier_slice, name, leaves, static)
        ).backward()

    assert len({call.name for call in calls}) == 15  # every CPU entry point
    assert {call.params.num_threads for call in calls} == {3}


PLENTY = (10_000, 10_000)  # units and pixels per unit of a call with work for all


def _cores() -> int:
    """The physical cores this process may run on, as the kernels count them."""
    return _workers(1 << 20, *PLENTY)


def test_worker_count_respects_torchs_threads():
    """Never more workers than ``torch.get_num_threads()``; one runs serially."""
    cores = _cores()
    assert 1 <= cores == _workers(1 << 19, *PLENTY)
    assert _workers(1, *PLENTY) == 1
    assert _workers(2, *PLENTY) == min(2, cores)
    assert _workers(3, *PLENTY) == min(3, cores)
    # nonsense is one worker, not zero
    assert _workers(0, *PLENTY) == 1
    assert _workers(-4, *PLENTY) == 1


def test_worker_count_is_at_most_the_units():
    """A pose (or row) is a worker's at once: fewer units, fewer workers."""
    assert _workers(8, 1, 1 << 20) == 1
    assert _workers(8, 3, 1 << 20) == min(3, _workers(8, 100, 1 << 20))
    assert _workers(8, 0, 1 << 20) == 1  # an empty batch runs (nothing) serially


def test_worker_count_scales_with_the_work():
    """One worker per ``CPU_GRAIN`` pixels: a small call wakes no pool thread."""
    cores = _cores()
    # a single-pose 16^3 slice (16 x 9 pixels), by rows and as a pose
    assert _workers(64, 16, 9) == 1
    assert _workers(64, 1, 16 * 9) == 1
    # just under / at two grains of work
    assert _workers(64, 2 * GRAIN - 1, 1) == 1
    assert _workers(64, 2 * GRAIN, 1) == min(2, cores)
    assert _workers(64, 64, GRAIN) == min(64, cores)
    # a cubic pixel is CUBIC_WORK linear ones
    assert _workers(64, 2 * GRAIN // CUBIC_WORK, 1, "cubic") == min(2, cores)
    assert _workers(64, 2 * GRAIN // CUBIC_WORK - 1, 1, "cubic") == 1


def _calling_thread_share(function, repeats: int = 5) -> list[float]:
    """Fraction of each call's wall time the calling thread spent computing.

    About 1 when the kernel runs on the calling thread; near 0 when it hands
    the work to the pool, as the calling thread then only waits.
    """
    function()
    shares = []
    for _ in range(repeats):
        wall, cpu = time.perf_counter(), time.thread_time()
        function()
        cpu, wall = time.thread_time() - cpu, time.perf_counter() - wall
        shares.append(cpu / wall)
    return shares


def _large_extraction():
    """A kernel-bound call: tricubic extraction of 16 slices of side 64."""
    g = torch.Generator().manual_seed(0)
    n = 64
    volume = torch.randn(n, n, n // 2 + 1, dtype=torch.complex64, generator=g)
    rotations = torch.linalg.qr(torch.randn(16, 3, 3, generator=g))[0]
    return lambda: run_extract_slices_3d(volume, rotations, None, None, 0.5, "cubic")


def test_one_torch_thread_runs_on_the_calling_thread(torch_threads):
    """``torch.set_num_threads(1)``: the calling thread does all the work."""
    torch.set_num_threads(1)
    assert max(_calling_thread_share(_large_extraction())) > 0.6


def test_several_torch_threads_share_a_large_call(torch_threads):
    """With threads to use, a large call goes to the pool (the caller waits).

    If a later Mojo runtime has the calling thread take a share of the work,
    this needs another signal; ``test_worker_count_*`` pin the policy itself.
    """
    if _cores() < 2:
        pytest.skip("one physical core: every call runs on the calling thread")
    torch.set_num_threads(4)
    assert min(_calling_thread_share(_large_extraction())) < 0.4


def test_a_small_call_runs_on_the_calling_thread():
    """A single-pose 16^3 extraction never leaves the calling thread."""
    g = torch.Generator().manual_seed(0)
    volume = torch.view_as_real(
        torch.randn(1, 16, 16, 9, dtype=torch.complex64, generator=g)
    ).contiguous()
    rotations = torch.eye(3).reshape(1, 1, 3, 3).contiguous()
    shifts_2d, shifts_3d = torch.zeros(1, 1, 2), torch.zeros(1, 1, 3)
    slices = torch.zeros(1, 1, 16, 9, 2)
    bufs = (volume, rotations, shifts_2d, shifts_3d, slices)
    params = _params(num_threads=64)._replace(radius_cutoff_sq=64.0)
    kernel = _loader.cpu_kernels().extract_central_slices_rfft_3d

    def many_calls():
        for _ in range(500):
            kernel(bufs, params)

    # the bare kernel, so that the call's Python overhead (which is all on the
    # calling thread either way) does not mask a wait for the pool
    assert max(_calling_thread_share(many_calls)) > 0.6
    assert slices.abs().sum() > 0


def _slice_inputs(bp: int, n: int = 24, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    w = n // 2 + 1
    return {
        "volume": torch.randn(n, n, w, dtype=torch.complex64, generator=g),
        "rotations": torch.linalg.qr(torch.randn(bp, 3, 3, generator=g))[0],
        "shifts_2d": torch.randn(bp, 2, generator=g),
        "shifts_3d": torch.randn(bp, 3, generator=g),
        "slices": torch.randn(1, bp, n, w, dtype=torch.complex64, generator=g),
        "weight_volume": torch.randn(n, n, w, generator=g),
        "n": n,
    }


# enough work for several workers (cubic: 8 x 24 x 13 pixels a pose), with one
# pose and with more poses than threads
@pytest.mark.parametrize("bp", [1, 2, 23])
def test_results_do_not_depend_on_the_thread_count(bp, torch_threads):
    """Gathers and pose gradients are bit-identical for any number of workers,
    also when the rows of one slice are shared between them; scatters agree to
    rounding (their sums are added in the order the workers get to them)."""
    inputs = _slice_inputs(bp)
    volume, rotations = inputs["volume"], inputs["rotations"]
    shifts_2d, shifts_3d = inputs["shifts_2d"], inputs["shifts_3d"]
    n = inputs["n"]

    def run():
        return {
            "extract": run_extract_slices_3d(
                volume, rotations, shifts_2d, None, 0.5, "cubic", 0.0, shifts_3d
            ),
            "weight_grad": run_slice_3d_weight_grad(
                inputs["weight_volume"],
                rotations,
                n,
                fftfreq_max=0.5,
                interpolation="cubic",
            ),
            "pose_grad": torch.cat(
                [
                    grad.flatten()
                    for grad in run_slice_3d_pose_grad(
                        volume,
                        rotations,
                        shifts_2d,
                        inputs["slices"],
                        fftfreq_max=0.5,
                        interpolation="cubic",
                        insert=False,
                        shifts_3d=shifts_3d,
                    )
                    if grad is not None
                ]
            ),
            "insert": run_insert_slices_3d(
                inputs["slices"],
                rotations,
                (n, n, n // 2 + 1),
                shifts_2d=shifts_2d,
                shifts_3d=shifts_3d,
                interpolation="cubic",
            )[0],
        }

    torch.set_num_threads(1)
    serial = run()
    assert all(value.abs().sum() > 0 for value in serial.values())
    for threads in (2, 3, max(torch_threads, 4)):
        torch.set_num_threads(threads)
        shared = run()
        for key in ("extract", "weight_grad", "pose_grad"):
            assert torch.equal(shared[key], serial[key]), (key, threads)
        if bp == 1:  # one pose is one worker's: the same sum in the same order
            assert torch.equal(shared["insert"], serial["insert"])
        else:
            assert_close(shared["insert"], serial["insert"], rtol=1e-5)


@pytest.mark.parametrize("name", OPS)
def test_operators_agree_with_one_thread(name, torch_threads):
    """Every operator and its gradients, one thread against the default."""
    tensors, static = op_inputs(name, bp=40)

    def run():
        leaves = {
            key: value.clone().requires_grad_(True) for key, value in tensors.items()
        }
        outputs = run_op(torch_fourier_slice, name, leaves, static)
        sum(output.abs().pow(2).sum() for output in outputs).backward()
        return [*outputs, *(leaf.grad for leaf in leaves.values())]

    default = run()
    torch.set_num_threads(1)
    for one, many in zip(run(), default, strict=True):
        assert_close(one.detach(), many.detach(), rtol=1e-5)
