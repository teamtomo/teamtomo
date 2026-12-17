"""Tests for the GPU interop helpers that run without a GPU.

The kernels' use of them (ordering with torch's own ops, in-place reads, Metal
heap residency) is tested by the packages with Mojo GPU kernels.
"""

import pytest
import torch

from teamtomo_mojo_utils import gpu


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
