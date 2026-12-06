"""The Mojo build / cache / load module is shared by copy between packages."""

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
