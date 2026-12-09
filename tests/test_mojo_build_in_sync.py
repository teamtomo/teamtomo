"""Modules the Mojo-backed packages share by copy."""

from pathlib import Path

PRIMITIVES = Path(__file__).parent.parent / "packages" / "primitives"
COPIES = [
    PRIMITIVES / "torch-fourier-slice/src/torch_fourier_slice/_backend/_mojo_build.py",
    PRIMITIVES
    / "torch-image-interpolation/src/torch_image_interpolation/_mojo_backend"
    / "_mojo_build.py",
]


def test_mojo_build_copies_are_identical():
    """Neither package depends on the other, so each carries the module. A fix
    made in one copy only would leave the other with the bug."""
    first, *others = (path.read_text() for path in COPIES)
    for path, content in zip(COPIES[1:], others, strict=True):
        assert content == first, f"{path} differs from {COPIES[0]}"


GPU_DEVICES_COPIES = [
    PRIMITIVES / "torch-fourier-slice/tests/_gpu_devices.py",
    PRIMITIVES / "torch-image-interpolation/tests/_gpu_devices.py",
]


def test_gpu_devices_test_helper_copies_are_identical():
    """Both packages' tests run in one pytest session, which imports
    ``_gpu_devices`` once: the copy imported first serves both."""
    first, *others = (path.read_text() for path in GPU_DEVICES_COPIES)
    for path, content in zip(GPU_DEVICES_COPIES[1:], others, strict=True):
        assert content == first, f"{path} differs from {GPU_DEVICES_COPIES[0]}"
