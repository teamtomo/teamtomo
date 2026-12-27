"""Tests for the GPU interop helpers: launch arguments and Metal heap residency.

The kernels' use of them (ordering with torch's own ops, in-place reads) is
tested by the packages with Mojo GPU kernels.
"""

import pathlib
import time

import pytest
import torch

from teamtomo_mojo_utils import KernelLoader, gpu
from teamtomo_mojo_utils.testing import MojoDevices

KERNELS = KernelLoader(
    pathlib.Path(__file__).parent / "_mojo",
    {"cpu": "copy_gpu", "gpu": "copy_gpu"},
    package="teamtomo-mojo-utils",
)
MOJO = MojoDevices(KERNELS.load_error)


def test_default_cuda_stream_is_passed_as_the_legacy_alias(monkeypatch):
    """torch reports its default stream as 0, which the kernels read as "Metal:
    use your own stream and synchronise the context" -- blocking every launch."""
    monkeypatch.setattr(gpu, "_cuda_raw_stream", lambda device: 0)

    assert gpu.stream_address(torch.device("cuda:0")) == gpu._CU_STREAM_LEGACY
    assert gpu._CU_STREAM_LEGACY != 0


def test_user_cuda_stream_is_passed_through(monkeypatch):
    monkeypatch.setattr(gpu, "_cuda_raw_stream", lambda device: 0x7F00DEADBEEF)

    assert gpu.stream_address(torch.device("cuda:1")) == 0x7F00DEADBEEF


def test_metal_has_no_stream_handoff():
    assert gpu.stream_address(torch.device("mps")) == 0


def test_device_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    assert gpu.device_index(torch.device("cuda")) == 2
    assert gpu.device_index(torch.device("cuda:1")) == 1
    assert gpu.device_index(torch.device("mps")) == 0


class _FakeCudaTensor:
    """What ``prepare_launch`` reads of a CUDA tensor, on a machine without one."""

    def __init__(self, address, numel=4):
        self._address = address
        self._numel = numel

    def data_ptr(self):
        return self._address

    def numel(self):
        return self._numel


def test_cuda_launch_addresses_are_the_data_pointers_then_the_stream(monkeypatch):
    monkeypatch.setattr(gpu, "_cuda_raw_stream", lambda device: 0xBEEF)
    bufs = (_FakeCudaTensor(0x1000), _FakeCudaTensor(0x2000, numel=0))

    addrs = gpu.prepare_launch(torch.device("cuda:0"), bufs)

    assert addrs == (0x1000, 0, 0xBEEF)  # an empty buffer has no address


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_metal_addresses_follow_views_into_one_buffer():
    base = torch.zeros(1024, device="mps")
    view = base[256:]

    assert gpu.device_address(view) - gpu.device_address(base) == 256 * 4
    assert gpu.device_address(base) != base.data_ptr()  # not the MTLBuffer object
    assert gpu.device_address(torch.empty(0, device="mps")) == 0
    addrs = gpu.prepare_launch(torch.device("mps"), (base, view))
    assert addrs == (gpu.device_address(base), gpu.device_address(view), 0)


@MOJO.requires("mps")
def test_metal_kernel_that_starts_late_still_reads_and_writes():
    """Metal evicts an idle heap after 1-2 s; the kernel then reads zeros and its
    writes are lost, without an error."""
    if gpu._heap_residency() is None:
        pytest.skip("needs the residency sets of macOS 15")
    source = torch.rand(8192 * 256, device="mps")
    target = torch.full_like(source, -1)
    addrs = gpu.prepare_launch(source.device, (source, target))

    time.sleep(2.5)
    KERNELS.kernels("gpu").copy_blocks(KERNELS.device_session(0), 8192, addrs)

    assert torch.equal(target.cpu(), source.cpu())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_metal_heaps_are_let_go_after_the_last_launch(monkeypatch):
    if gpu._heap_residency() is None:
        pytest.skip("needs the residency sets of macOS 15")
    monkeypatch.setattr(gpu, "_RESIDENCY_TICK_S", 0.05)
    residency = gpu.HeapResidency.create(
        torch.zeros(1, device="mps").untyped_storage().data_ptr()
    )
    big = torch.zeros(64 * 2**20, device="mps")
    residency.hold([big])
    torch.mps.synchronize()
    held = torch.mps.driver_allocated_memory()
    del big
    time.sleep(1)
    torch.mps.empty_cache()

    assert not residency._idle_ticks
    assert held - torch.mps.driver_allocated_memory() >= 200 * 2**20
