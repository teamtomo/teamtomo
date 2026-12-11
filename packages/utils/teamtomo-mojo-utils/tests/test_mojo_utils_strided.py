"""Strided tensor arguments: the Python description and the Mojo ``StridedTensor``.

The Mojo half is built with the real compiler into small probe modules (cached
after the first run), which copy a described tensor into a dense output on the
CPU and on the GPUs present.
"""

import functools
import pathlib
import tempfile

import pytest
import torch

from teamtomo_mojo_utils import MOJO_INCLUDE_DIR, MojoNotInstalledError, build
from teamtomo_mojo_utils.gpu import device_address, gpu_address, pre_launch_sync
from teamtomo_mojo_utils.strided import (
    StridedArg,
    is_dense,
    is_non_overlapping,
    resolved,
    strided_arg,
)

# ---------------------------------------------------------------------------
# the description (Python)
# ---------------------------------------------------------------------------


def test_contiguous_tensor():
    t = torch.zeros(2, 3, 4)
    arg = strided_arg(t)
    assert arg == StridedArg(
        t.data_ptr(), (2, 3, 4), (12, 4, 1), torch.float32, t.device
    )


def test_views_are_described_as_they_lie():
    base = torch.zeros(5, 6, 7)
    view = base[1:, ::2, 3:].transpose(0, 2)
    arg = strided_arg(view)
    assert arg.address == view.data_ptr() == base.data_ptr() + 4 * (42 + 3)
    assert arg.shape == (4, 3, 4)
    assert arg.strides == (1, 14, 42)


def test_expanded_axes_have_stride_zero():
    arg = strided_arg(torch.zeros(3, 1).expand(3, 5))
    assert arg.shape == (3, 5)
    assert arg.strides == (1, 0)


def test_complex_is_interleaved_with_doubled_strides():
    t = torch.zeros(4, 6, dtype=torch.complex64)[:, ::3].t()
    arg = strided_arg(t)
    assert arg.dtype == torch.float32
    assert arg.shape == (2, 4, 2)
    assert arg.strides == (6, 12, 1)
    assert strided_arg(t.to(torch.complex128)).dtype == torch.float64


def test_real_tensors_can_have_the_inner_axis_too():
    t = torch.zeros(4, 6)
    assert strided_arg(t, inner_axis=True).shape == (4, 6, 1)
    assert strided_arg(t, inner_axis=True).strides == (6, 1, 1)
    complex_arg = strided_arg(t.to(torch.complex64), inner_axis=True)
    assert complex_arg.shape == (4, 6, 2)


def test_rank_pads_with_leading_unit_axes():
    arg = strided_arg(torch.zeros(4, 6), rank=4)
    assert arg.shape == (1, 1, 4, 6)
    assert arg.strides == (0, 0, 6, 1)
    with pytest.raises(ValueError, match="rank 1"):
        strided_arg(torch.zeros(4, 6), rank=1)


def test_lazy_bits_are_refused_and_resolved():
    z = torch.randn(3, 4, dtype=torch.complex64)
    for lazy in (z.conj(), z.conj().imag):
        with pytest.raises(ValueError, match="lazy"):
            strided_arg(lazy)
        values = resolved(lazy)
        assert not (values.is_conj() or values.is_neg())
        torch.testing.assert_close(values, lazy)
        strided_arg(values)


def test_resolved_keeps_a_plain_view_as_it_is():
    view = torch.zeros(4, 6).t()
    assert resolved(view) is view


def test_writable_refuses_overlapping_layouts():
    with pytest.raises(ValueError, match="overlap"):
        strided_arg(torch.zeros(3, 1).expand(3, 5), writable=True)
    strided_arg(torch.zeros(6, 6)[::2, 1::3], writable=True)  # gaps are fine


@pytest.mark.parametrize(
    ("shape", "strides", "non_overlapping", "dense"),
    [
        ((2, 3), (3, 1), True, True),
        ((2, 3), (1, 2), True, True),  # transposed
        ((2, 3), (6, 2), True, False),  # stepped: gaps
        ((2, 3), (0, 1), False, False),  # expanded
        ((1, 3), (0, 1), True, True),  # extent 1: its stride is irrelevant
        ((2, 3), (2, 1), False, False),  # rows overlap
        ((4, 2, 3), (6, 1, 2), True, True),  # channels-last
    ],
)
def test_layout_predicates(shape, strides, non_overlapping, dense):
    assert is_non_overlapping(shape, strides) == non_overlapping
    assert is_dense(shape, strides) == dense


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_mps_address_is_the_metal_gpu_address_at_the_storage_offset():
    base = torch.zeros(10, 8, device="mps")
    view = base[3:, 2:]
    arg = strided_arg(view)
    assert arg.address == device_address(view) == gpu_address(base) + 4 * (3 * 8 + 2)
    assert arg.device == view.device


# ---------------------------------------------------------------------------
# StridedTensor (Mojo), read on every device
# ---------------------------------------------------------------------------

COPY_ONE = """
from teamtomo_strided import StridedTensor

comptime T4 = StridedTensor[DType.float32, 4]
comptime F32Ptr = T4.Ptr


@always_inline
def _copy_one(src: T4, dst: F32Ptr, i: Int):
    # unravel the dense index i over src's shape; the last axis (re, im)
    # pairs are loaded as one vector when it has 2 elements
    var r = i
    var idx = Array[Int, 3](uninitialized=True)
    comptime for j in range(3):
        comptime a = 2 - j
        idx[a] = r % src.dim(a)
        r //= src.dim(a)
    var o = src.offset(idx[0], idx[1], idx[2], 0)
    if src.dim(3) == 2:
        dst.unsafe_store(offset=i * 2, val=src.load[2](o))
    else:
        dst[unsafe_offset=i] = src[idx[0], idx[1], idx[2], 0]
"""

# The CPU and GPU probes are separate modules: Mojo refuses to compile GPU code
# on a machine without an accelerator (CPU-only CI runners).
PROBES = {
    "cpu": """
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from copy_one import F32Ptr, T4, _copy_one


def dense_copy(arg: PythonObject, out_addr: PythonObject) raises -> PythonObject:
    var src = T4.from_python(arg)
    var dst = F32Ptr(unsafe_from_address=Int(py=out_addr))
    for i in range(src.dim(0) * src.dim(1) * src.dim(2)):
        _copy_one(src, dst, i)
    return PythonObject(src.is_contiguous())


@export
def PyInit_strided_probe_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("strided_probe_cpu")
        m.def_function[dense_copy]("dense_copy")
        return m.finalize()
    except e:
        abort(String("failed to create strided_probe_cpu: ", e))
""",
    "gpu": """
from max.gpu import global_idx
from std.math import ceildiv
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext

from copy_one import F32Ptr, T4, _copy_one


def _copy_kernel(src: T4, dst: F32Ptr, n: Int64):
    var i = global_idx.x
    if i < Int(n):
        _copy_one(src, dst, i)


def dense_copy(arg: PythonObject, out_addr: PythonObject) raises -> PythonObject:
    var src = T4.from_python(arg)
    var dst = F32Ptr(unsafe_from_address=Int(py=out_addr))
    var n = src.dim(0) * src.dim(1) * src.dim(2)
    var ctx = DeviceContext()
    var f = ctx.compile_function[_copy_kernel]()
    ctx.enqueue_function(f, src, dst, Int64(n), grid_dim=ceildiv(n, 64), block_dim=64)
    ctx.synchronize()
    return PythonObject(src.is_contiguous())


@export
def PyInit_strided_probe_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("strided_probe_gpu")
        m.def_function[dense_copy]("dense_copy")
        return m.finalize()
    except e:
        abort(String("failed to create strided_probe_gpu: ", e))
""",
}


def _mojo_target():
    """mojo's build target on this machine, or None without mojo."""
    try:
        return build.effective_target()
    except MojoNotInstalledError:
        return None


@functools.cache
def _probe(kind):
    target = _mojo_target()
    if target is None:
        pytest.skip("needs the mojo package")
    if kind == "gpu" and "--target-accelerator" not in target:
        pytest.skip("needs a GPU mojo can target")
    name = f"strided_probe_{kind}"
    source_dir = pathlib.Path(tempfile.mkdtemp(prefix=name))
    (source_dir / f"{name}.mojo").write_text(PROBES[kind])
    (source_dir / "copy_one.mojo").write_text(COPY_ONE)
    return build.load_extension(name, source_dir, [MOJO_INCLUDE_DIR])


def _views(device):
    """(name, view) pairs of 3-D tensors in every layout ``strided_arg`` takes."""
    g = torch.Generator().manual_seed(0)
    base = torch.randn(7, 8, 9, generator=g).to(device)
    zbase = torch.randn(7, 8, 9, dtype=torch.complex64, generator=g).to(device)
    return [
        ("contiguous", base[:3, :4, :5].contiguous()),
        ("permuted", base.permute(2, 0, 1)),
        ("stepped", base[1::2, ::3, 2:]),
        ("expanded", base[:, :1, :].expand(7, 5, 9)),
        ("complex permuted", zbase.permute(1, 2, 0)),
        ("complex stepped", zbase[2:, 1::2, ::4]),
    ]


DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="no MPS device"
        ),
    ),
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_mojo_reads_every_layout_in_place(device):
    probe = _probe("cpu" if device == "cpu" else "gpu")
    for name, view in _views(device):
        out = torch.empty(view.shape, dtype=view.dtype, device=device)
        arg = strided_arg(view, inner_axis=True)
        pre_launch_sync(view.device, view, out)
        address = out.data_ptr() if device != "mps" else device_address(out)
        contiguous = probe.dense_copy(arg, address)
        if device == "cuda":
            torch.cuda.synchronize()
        assert contiguous == view.is_contiguous(), name
        torch.testing.assert_close(out.cpu(), view.cpu(), rtol=0, atol=0, msg=name)
