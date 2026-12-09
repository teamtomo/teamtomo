"""Input checks of the API, on both backends.

Every bad call runs on the Mojo backend (:mod:`torch_fourier_slice`) and on the
torch reference (:mod:`torch_fourier_slice.reference`),
which must reject it with the same ``ValueError``. Each bad call is a valid call
(:func:`_valid_kwargs`, checked to run by :func:`test_valid_call_runs`) with one
argument replaced.

The messages name the public argument, what was expected and what was passed.
"""

import pytest
import torch
from _fourier_cases import (
    LINE_KINDS,
    N_POSES,
    SIDELENGTH,
    VOLUME_SHAPE,
    line_function,
    random_directions,
    random_image_rfft,
    random_lines_rfft,
    random_rotations,
    random_volume_rfft,
    rfft_layouts,
)
from _ops import BACKENDS, DEVICES, requires_mojo
from scipy.spatial.transform import Rotation

from torch_fourier_slice._backend import _validation

N = 8  # real-space side of every volume and image
W = N // 2 + 1  # its rfft width
BP = 3  # poses
BV = 2  # channels of the multichannel functions

FUNCTIONS = [
    "extract_central_slices_rfft_3d",
    "extract_central_lines_rfft_3d",
    "extract_central_lines_rfft_2d",
    "insert_central_slices_rfft_3d",
    "insert_central_lines_rfft_3d",
    "insert_central_lines_rfft_2d",
    "project_3d_to_2d",
    "project_2d_to_1d",
    "backproject_2d_to_3d",
]
ALL_FUNCTIONS = FUNCTIONS + [f"{name}_multichannel" for name in FUNCTIONS]


def _complex(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.complex64)


def _real(*shape: int) -> torch.Tensor:
    return torch.zeros(shape)


def _rotations(*shape: int) -> torch.Tensor:
    return torch.eye(3).expand(*shape, 3, 3).contiguous()


def _directions(*shape: int) -> torch.Tensor:
    """Unit vectors along the last axis (x), ``shape[-1]`` components each."""
    directions = torch.zeros(shape)
    directions[..., 0] = 1.0
    return directions


def _valid_kwargs(name: str) -> dict:
    """Arguments ``name`` accepts: ``BP`` poses, ``BV`` channels if multichannel."""
    bv = (BV,) if name.endswith("_multichannel") else ()
    base = name.removesuffix("_multichannel")
    rotations = _rotations(BP)
    if base == "extract_central_slices_rfft_3d":
        return {"volume_rfft": _complex(*bv, N, N, W), "rotation_matrices": rotations}
    if base == "extract_central_lines_rfft_3d":
        return {"volume_rfft": _complex(*bv, N, N, W), "directions": _directions(BP, 3)}
    if base == "extract_central_lines_rfft_2d":
        return {"image_rfft": _complex(*bv, N, W), "directions": _directions(BP, 2)}
    if base == "insert_central_slices_rfft_3d":
        return {
            "image_rfft": _complex(BP, *bv, N, W),
            "volume_shape": (N, N, N),
            "rotation_matrices": rotations,
        }
    if base == "insert_central_lines_rfft_3d":
        return {
            "lines": _complex(BP, *bv, W),
            "volume_shape": (N, N, N),
            "directions": _directions(BP, 3),
        }
    if base == "insert_central_lines_rfft_2d":
        return {
            "lines": _complex(BP, *bv, W),
            "image_shape": (N, N),
            "directions": _directions(BP, 2),
        }
    if base == "project_3d_to_2d":
        return {"volume": _real(*bv, N, N, N), "rotation_matrices": rotations}
    if base == "project_2d_to_1d":
        return {"image": _real(*bv, N, N), "directions": _directions(BP, 2)}
    if base == "backproject_2d_to_3d":
        return {"images": _real(BP, *bv, N, N), "rotation_matrices": rotations}
    raise KeyError(name)


def _call(backend, name: str, **overrides):
    return getattr(backend, name)(**{**_valid_kwargs(name), **overrides})


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ALL_FUNCTIONS)
def test_valid_call_runs(backend, name):
    """The baseline every bad call below changes one argument of."""
    _call(backend, name)


def _case(name: str, match: str, id: str, **overrides):
    return pytest.param(name, overrides, match, id=f"{name}-{id}")


def _cases_for(names: list[str], match: str, id: str, **overrides):
    return [_case(name, match, id, **overrides) for name in names]


def _multichannel(names: list[str]) -> list[str]:
    return [f"{name}_multichannel" for name in names]


# a single-channel function given a batch, and a multichannel one given none
RANK_CASES = [
    _case(
        "extract_central_slices_rfft_3d",
        r"volume_rfft must be \(d, h, w\)",
        "batched",
        volume_rfft=_complex(BV, N, N, W),
    ),
    _case(
        "extract_central_slices_rfft_3d_multichannel",
        r"volume_rfft must be \(bv, d, h, w\)",
        "unbatched",
        volume_rfft=_complex(N, N, W),
    ),
    _case(
        "extract_central_lines_rfft_3d",
        r"volume_rfft must be \(d, h, w\)",
        "batched",
        volume_rfft=_complex(BV, N, N, W),
    ),
    _case(
        "extract_central_lines_rfft_3d_multichannel",
        r"volume_rfft must be \(bv, d, h, w\)",
        "unbatched",
        volume_rfft=_complex(N, N, W),
    ),
    _case(
        "extract_central_lines_rfft_2d",
        r"image_rfft must be \(h, w\)",
        "batched",
        image_rfft=_complex(BV, N, W),
    ),
    _case(
        "extract_central_lines_rfft_2d_multichannel",
        r"image_rfft must be \(bv, h, w\)",
        "unbatched",
        image_rfft=_complex(N, W),
    ),
    _case(
        "insert_central_slices_rfft_3d",
        r"image_rfft must be \(bp, h, w\)",
        "batched",
        image_rfft=_complex(BP, BV, N, W),
    ),
    _case(
        "insert_central_slices_rfft_3d_multichannel",
        r"image_rfft must be \(bp, bv, h, w\)",
        "unbatched",
        image_rfft=_complex(BP, N, W),
    ),
    _case(
        "insert_central_lines_rfft_3d",
        r"lines must be \(bp, w\)",
        "batched",
        lines=_complex(BP, BV, W),
    ),
    _case(
        "insert_central_lines_rfft_3d_multichannel",
        r"lines must be \(bp, bv, w\)",
        "unbatched",
        lines=_complex(BP, W),
    ),
    _case(
        "insert_central_lines_rfft_2d",
        r"lines must be \(bp, w\)",
        "batched",
        lines=_complex(BP, BV, W),
    ),
    _case(
        "insert_central_lines_rfft_2d_multichannel",
        r"lines must be \(bp, bv, w\)",
        "unbatched",
        lines=_complex(BP, W),
    ),
    _case(
        "project_3d_to_2d",
        r"volume must be \(d, d, d\)",
        "batched",
        volume=_real(BV, N, N, N),
    ),
    _case(
        "project_3d_to_2d_multichannel",
        r"volume must be \(bv, d, d, d\)",
        "unbatched",
        volume=_real(N, N, N),
    ),
    _case(
        "project_2d_to_1d",
        r"image must be \(d, d\)",
        "batched",
        image=_real(BV, N, N),
    ),
    _case(
        "project_2d_to_1d_multichannel",
        r"image must be \(bv, d, d\)",
        "unbatched",
        image=_real(N, N),
    ),
    _case(
        "backproject_2d_to_3d",
        r"images must be \(bp, d, d\)",
        "batched",
        images=_real(BP, BV, N, N),
    ),
    _case(
        "backproject_2d_to_3d_multichannel",
        r"images must be \(bp, bv, d, d\)",
        "unbatched",
        images=_real(BP, N, N),
    ),
]

_COMPLEX_SLICES = r"image_rfft must be a complex tensor .* got dtype torch.float32"

# the volumes, images and lines themselves, and the shapes to insert into
DATA_CASES = [
    *_cases_for(
        ["extract_central_slices_rfft_3d", "extract_central_lines_rfft_3d"],
        r"volume_rfft must be a complex tensor .* got dtype torch.float32",
        "real-volume",
        volume_rfft=_real(N, N, W),
    ),
    _case(
        "extract_central_lines_rfft_2d",
        r"image_rfft must be a complex tensor .* got dtype torch.float32",
        "real-image",
        image_rfft=_real(N, W),
    ),
    _case(
        "extract_central_lines_rfft_2d",
        r"image_rfft must be the rfft of a square image: rfft width w=6 must equal "
        r"h // 2 \+ 1 = 5 \(shape \(8, 6\)\)",
        "rfft-width",
        image_rfft=_complex(N, W + 1),
    ),
    _case(
        "extract_central_slices_rfft_3d",
        "output_shape .* must be square",
        "output-shape",
        output_shape=(N, N - 2),
    ),
    _case(
        "insert_central_slices_rfft_3d",
        _COMPLEX_SLICES,
        "real-slices",
        image_rfft=_real(BP, N, W),
    ),
    _case(
        "insert_central_slices_rfft_3d_multichannel",
        _COMPLEX_SLICES,
        "real-slices",
        image_rfft=_real(BP, BV, N, W),
    ),
    _case(
        "insert_central_slices_rfft_3d",
        r"image_rfft must hold the rfft of square images, .* got h=8, w=6 "
        r"where h // 2 \+ 1 = 5",
        "rfft-width",
        image_rfft=_complex(BP, N, W + 1),
    ),
    # the shapes are quoted as passed, also by the (pose-major) multichannel form
    _case(
        "insert_central_slices_rfft_3d",
        r"weights must have the shape of image_rfft, \(3, 8, 5\); "
        r"got \(4, 8, 5\)",
        "weights-shape",
        weights=_real(BP + 1, N, W),
    ),
    _case(
        "insert_central_slices_rfft_3d_multichannel",
        r"weights must have the shape of image_rfft, \(3, 2, 8, 5\); "
        r"got \(4, 2, 8, 5\)",
        "weights-shape",
        weights=_real(BP + 1, BV, N, W),
    ),
    *_cases_for(
        ["insert_central_lines_rfft_3d", "insert_central_lines_rfft_2d"],
        "lines must be complex",
        "real-lines",
        lines=_real(BP, W),
    ),
    *_cases_for(
        ["insert_central_lines_rfft_3d", "insert_central_lines_rfft_2d"],
        r"weights must have the shape of lines, \(3, 5\); got \(4, 5\)",
        "weights-shape",
        weights=_real(BP + 1, W),
    ),
    *_cases_for(
        _multichannel(["insert_central_lines_rfft_3d", "insert_central_lines_rfft_2d"]),
        r"weights must have the shape of lines, \(3, 2, 5\); got \(4, 2, 5\)",
        "weights-shape",
        weights=_real(BP + 1, BV, W),
    ),
    *_cases_for(
        ["insert_central_slices_rfft_3d", "insert_central_lines_rfft_3d"],
        r"volume_shape \(8, 8, 6\) must be cubic",
        "non-cubic",
        volume_shape=(N, N, N - 2),
    ),
    *_cases_for(
        ["insert_central_slices_rfft_3d", "insert_central_lines_rfft_3d"],
        r"volume_shape \(8, 8\) must be cubic",
        "volume-shape-2d",
        volume_shape=(N, N),
    ),
    *_cases_for(
        ["insert_central_slices_rfft_3d", "insert_central_lines_rfft_3d"],
        r"volume_shape side length \(0\) must be positive",
        "empty",
        volume_shape=(0, 0, 0),
    ),
    _case(
        "insert_central_lines_rfft_2d",
        r"image_shape \(8, 6\) must be square",
        "non-square",
        image_shape=(N, N - 2),
    ),
    _case(
        "insert_central_lines_rfft_2d",
        r"image_shape side length \(0\) must be positive",
        "empty",
        image_shape=(0, 0),
    ),
    *_cases_for(
        ["project_3d_to_2d"],
        "volume must be cubic",
        "non-cubic",
        volume=_real(N, N, N - 2),
    ),
    *_cases_for(
        ["project_3d_to_2d_multichannel"],
        "volume must be cubic",
        "non-cubic",
        volume=_real(BV, N, N, N - 2),
    ),
    *_cases_for(
        ["project_2d_to_1d"],
        "image must be square",
        "non-square",
        image=_real(N, N - 2),
    ),
    *_cases_for(
        ["project_2d_to_1d_multichannel"],
        "image must be square",
        "non-square",
        image=_real(BV, N, N - 2),
    ),
    _case(
        "backproject_2d_to_3d",
        r"images must be square, got shape \(3, 8, 6\)",
        "non-square",
        images=_real(BP, N, N - 2),
    ),
    *_cases_for(
        ["project_3d_to_2d", "project_2d_to_1d", "backproject_2d_to_3d"],
        r"pad_factor must be >= 1.0",
        "pad-factor",
        pad_factor=0.5,
    ),
    *_cases_for(
        ["insert_central_slices_rfft_3d", "insert_central_lines_rfft_3d"],
        "volume_shape must be a sequence of 3 equal ints, got 8",
        "volume-shape-int",
        volume_shape=N,
    ),
    _case(
        "insert_central_lines_rfft_2d",
        "image_shape must be a sequence of 2 equal ints, got 8",
        "image-shape-int",
        image_shape=N,
    ),
    # the kernels compare squared radii: a negative cutoff once acted as its
    # absolute value, and NaN as no cutoff
    *_cases_for(
        FUNCTIONS,
        "fftfreq_max must be a non-negative frequency",
        "negative-cutoff",
        fftfreq_max=-0.25,
    ),
    *_cases_for(
        FUNCTIONS,
        "fftfreq_max must be a non-negative frequency",
        "nan-cutoff",
        fftfreq_max=float("nan"),
    ),
]

# the size of the output: a positive side, square for slices
OUTPUT_CASES = [
    _case(
        "extract_central_slices_rfft_3d",
        r"output_shape side length \(0\) must be positive",
        "output-shape-empty",
        output_shape=(0, 0),
    ),
    _case(
        "extract_central_slices_rfft_3d",
        r"output_shape side length \(-8\) must be positive",
        "output-shape-negative",
        output_shape=(-N, -N),
    ),
    _case(
        "extract_central_slices_rfft_3d",
        "output_shape must be a sequence of 2 equal ints, got 8",
        "output-shape-int",
        output_shape=N,
    ),
    _case(
        "extract_central_slices_rfft_3d",
        r"output_shape \(8, 8, 8\) must be square",
        "output-shape-3d",
        output_shape=(N, N, N),
    ),
    *_cases_for(
        ["extract_central_lines_rfft_3d", "extract_central_lines_rfft_2d"],
        "output_length must be a positive int or None, got 0",
        "output-length-zero",
        output_length=0,
    ),
    *_cases_for(
        ["extract_central_lines_rfft_3d", "extract_central_lines_rfft_2d"],
        "output_length must be a positive int or None, got -8",
        "output-length-negative",
        output_length=-N,
    ),
]

SLICES = ["extract_central_slices_rfft_3d", "insert_central_slices_rfft_3d"]
LINES_3D = ["extract_central_lines_rfft_3d", "insert_central_lines_rfft_3d"]
LINES_2D = ["extract_central_lines_rfft_2d", "insert_central_lines_rfft_2d"]


# the poses and shifts: each must broadcast to (b, bp, ...) with b 1 or the
# channel count, and give one entry per pose
POSE_CASES = [
    *_cases_for(
        SLICES,
        r"rotation_matrices must be \(3, 3\), \(bp, 3, 3\) or \(bv, bp, 3, 3\), "
        r"got shape \(3, 3, 4\)",
        "rotations-3x4",
        rotation_matrices=torch.zeros(BP, 3, 4),
    ),
    *_cases_for(
        SLICES,
        r"rotation_matrices must be .* got shape \(1, 1, 3, 3, 3\)",
        "rotations-5d",
        rotation_matrices=_rotations(1, 1, BP),
    ),
    *_cases_for(
        _multichannel(SLICES),
        r"rotation_matrices of shape \(3, 3, 3, 3\) has a leading batch of 3, "
        r"which must be 1 or the number of channels bv = 2",
        "rotations-batch",
        rotation_matrices=_rotations(BV + 1, BP),
    ),
    _case(
        "insert_central_slices_rfft_3d",
        "rotation_matrices gives 4 poses for 3 slices",
        "rotations-count",
        rotation_matrices=_rotations(BP + 1),
    ),
    *_cases_for(
        LINES_3D,
        r"directions must be \(3,\), \(bp, 3\) or \(bv, bp, 3\), "
        r"got shape \(3, 2\)",
        "directions-2-vectors",
        directions=_directions(BP, 2),
    ),
    *_cases_for(
        LINES_3D,
        r"directions must be .* got shape \(1, 1, 3, 3\)",
        "directions-4d",
        directions=_directions(1, 1, BP, 3),
    ),
    *_cases_for(
        _multichannel(LINES_3D),
        r"directions of shape \(3, 3, 3\) has a leading batch of 3, which must "
        r"be 1 or the number of channels bv = 2",
        "directions-batch",
        directions=_directions(BV + 1, BP, 3),
    ),
    *_cases_for(
        LINES_2D,
        r"directions must be \(2,\), \(bp, 2\) or \(bv, bp, 2\), "
        r"got shape \(3, 3\)",
        "directions-3-vectors",
        directions=_directions(BP, 3),
    ),
    *_cases_for(
        LINES_2D,
        r"directions must be .* got shape \(1, 1, 3, 2\)",
        "directions-4d",
        directions=_directions(1, 1, BP, 2),
    ),
    *_cases_for(
        _multichannel(LINES_2D),
        r"directions of shape \(3, 3, 2\) has a leading batch of 3, which must "
        r"be 1 or the number of channels bv = 2",
        "directions-batch",
        directions=_directions(BV + 1, BP, 2),
    ),
    _case(
        "insert_central_lines_rfft_3d",
        "directions gives 4 poses for 3 lines",
        "directions-count",
        directions=_directions(BP + 1, 3),
    ),
    _case(
        "insert_central_lines_rfft_2d",
        "directions gives 4 poses for 3 lines",
        "directions-count",
        directions=_directions(BP + 1, 2),
    ),
    *_cases_for(
        SLICES + LINES_2D,
        r"shifts_2d must be \(bp, 2\) or \(bv, bp, 2\), got shape \(3, 3\)",
        "shifts-2d-3-vectors",
        shifts_2d=_real(BP, 3),
    ),
    *_cases_for(
        SLICES + LINES_2D,
        r"shifts_2d must be \(bp, 2\) or \(bv, bp, 2\), got shape \(2,\)",
        "shifts-2d-1d",
        shifts_2d=_real(2),
    ),
    *_cases_for(
        _multichannel(SLICES + LINES_2D),
        r"shifts_2d of shape \(3, 3, 2\) has a leading batch of 3, which must "
        r"be 1 or the number of channels bv = 2",
        "shifts-2d-batch",
        shifts_2d=_real(BV + 1, BP, 2),
    ),
    *_cases_for(
        SLICES + LINES_2D,
        r"shifts_2d of shape \(4, 2\) holds 4 entries for 3 poses",
        "shifts-2d-count",
        shifts_2d=_real(BP + 1, 2),
    ),
    *_cases_for(
        SLICES + LINES_3D,
        r"shifts_3d must be \(bp, 3\) or \(bv, bp, 3\), got shape \(3, 2\)",
        "shifts-3d-2-vectors",
        shifts_3d=_real(BP, 2),
    ),
    *_cases_for(
        SLICES + LINES_3D,
        r"shifts_3d must be \(bp, 3\) or \(bv, bp, 3\), got shape \(3,\)",
        "shifts-3d-1d",
        shifts_3d=_real(3),
    ),
    *_cases_for(
        _multichannel(SLICES + LINES_3D),
        r"shifts_3d of shape \(3, 3, 3\) has a leading batch of 3, which must "
        r"be 1 or the number of channels bv = 2",
        "shifts-3d-batch",
        shifts_3d=_real(BV + 1, BP, 3),
    ),
    *_cases_for(
        SLICES + LINES_3D,
        r"shifts_3d of shape \(4, 3\) holds 4 entries for 3 poses",
        "shifts-3d-count",
        shifts_3d=_real(BP + 1, 3),
    ),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("name", "overrides", "match"),
    RANK_CASES + DATA_CASES + OUTPUT_CASES + POSE_CASES,
)
def test_bad_input_raises(backend, name, overrides, match):
    with pytest.raises(ValueError, match=match):
        _call(backend, name, **overrides)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_zero_cutoff_runs(backend, name):
    """``fftfreq_max=0`` is a cutoff (it keeps the DC sample), not an error."""
    _call(backend, name, fftfreq_max=0.0)


def test_validate_reconstruction_rank():
    """An rfft volume of the wrong rank (the public functions reject it first)."""
    with pytest.raises(ValueError, match=r"must be \(d, h, w\) or \(bv, d, h, w\)"):
        _validation.validate_reconstruction(_complex(N, W))


def test_validate_image_2d_rank():
    """An rfft image of the wrong rank (the public functions reject it first)."""
    with pytest.raises(ValueError, match=r"must be \(h, w\) or \(bv, h, w\)"):
        _validation.validate_image_2d(_complex(W))


@requires_mojo
def test_mojo_insert_slices_real_input():
    """The Mojo scatter's own check (the Hermitian insertion rejects it first)."""
    from torch_fourier_slice._backend._slice_3d import (
        run_insert_slices_3d,
    )

    with pytest.raises(ValueError, match="slices must be complex"):
        run_insert_slices_3d(_real(1, BP, N, W), _rotations(BP), (N, N, W))


def _rotations_realspace(n: int, seed: int = 7) -> torch.Tensor:
    """Random rotation matrices."""
    xyz = torch.tensor(
        Rotation.random(n, random_state=seed).as_matrix(), dtype=torch.float32
    )
    return torch.flip(xyz, dims=(-2, -1)).contiguous()


@pytest.mark.parametrize("volume_rfft_shape", [(16, 16, 10), (16, 16, 8)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_rejects_non_cubic_volume(
    backend, volume_rfft_shape
):
    """The rfft width must be h // 2 + 1, as for a cube: raise otherwise."""
    volume_rfft = torch.zeros(volume_rfft_shape, dtype=torch.complex64)
    with pytest.raises(ValueError, match="rfft width"):
        backend.extract_central_slices_rfft_3d(
            volume_rfft=volume_rfft, rotation_matrices=torch.eye(3)[None]
        )


@pytest.mark.parametrize("volume_rfft_shape", [(15, 16, 9), (17, 16, 9)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_rejects_depth_not_height(
    backend, volume_rfft_shape
):
    """A volume with d != h is not cubic, even when (h, w_rfft) is square."""
    volume_rfft = torch.zeros(volume_rfft_shape, dtype=torch.complex64)
    with pytest.raises(ValueError, match="cubic volume"):
        backend.extract_central_slices_rfft_3d(
            volume_rfft=volume_rfft, rotation_matrices=torch.eye(3)[None]
        )
    with pytest.raises(ValueError, match="cubic volume"):
        backend.extract_central_slices_rfft_3d_multichannel(
            volume_rfft=volume_rfft.unsqueeze(0), rotation_matrices=torch.eye(3)[None]
        )


@pytest.mark.parametrize("volume_rfft_shape", [(15, 16, 9), (17, 16, 9)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_lines_rfft_3d_rejects_depth_not_height(
    backend, volume_rfft_shape
):
    """The central lines read the same volumes as the slices."""
    volume_rfft = torch.zeros(volume_rfft_shape, dtype=torch.complex64)
    with pytest.raises(ValueError, match="cubic volume"):
        backend.extract_central_lines_rfft_3d(
            volume_rfft, torch.tensor([[0.0, 0.0, 1.0]])
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_invalid_interpolation_raises(backend):
    """An unknown interpolation name is rejected."""
    vol = torch.randn(8, 8, 8)
    rfft, _ = rfft_layouts(vol)
    with pytest.raises(ValueError, match="interpolation"):
        backend.extract_central_slices_rfft_3d(
            rfft,
            zyx_matrices=True,
            rotation_matrices=torch.eye(3).reshape(1, 3, 3),
            interpolation="nope",
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_rank_errors(backend):
    """Passing the wrong rank names the function that does handle it."""
    rotations = _rotations_realspace(2)
    with pytest.raises(ValueError, match="project_3d_to_2d_multichannel"):
        backend.project_3d_to_2d(torch.randn(2, 8, 8, 8), rotations)
    with pytest.raises(ValueError, match="backproject_2d_to_3d_multichannel"):
        backend.backproject_2d_to_3d(torch.randn(2, 3, 8, 8), rotations)
    with pytest.raises(ValueError, match="pad_factor"):
        backend.project_3d_to_2d(torch.randn(8, 8, 8), rotations, pad_factor=0.5)
    with pytest.raises(ValueError, match="project_2d_to_1d_multichannel"):
        backend.project_2d_to_1d(torch.randn(2, 8, 8), torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "matrix", [torch.eye(3), torch.zeros(2, 2)], ids=["not-2x2", "singular"]
)
def test_transform_matrix_must_be_an_invertible_2x2(backend, matrix):
    with pytest.raises(ValueError, match="transform_matrix"):
        backend.extract_central_slices_rfft_3d(
            random_volume_rfft(),
            random_rotations(N_POSES, seed=4),
            transform_matrix=matrix,
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "target", ["insert_central_slices_rfft_3d", "backproject_2d_to_3d"]
)
def test_transform_matrix_that_requires_grad_raises_on_insertion(target, backend):
    """The insertion and backprojection give the matrix no gradient, so asking
    for one raises rather than drops it."""
    function = getattr(backend, target)
    rotations = random_rotations(N_POSES, seed=4)
    if target == "insert_central_slices_rfft_3d":
        args = (random_image_rfft(N_POSES), VOLUME_SHAPE, rotations)
    else:
        args = (torch.randn(N_POSES, SIDELENGTH, SIDELENGTH), rotations)
    matrix = torch.tensor([[1.1, 0.0], [0.0, 0.95]], requires_grad=True)
    with pytest.raises(NotImplementedError, match="transform_matrix"):
        function(*args, transform_matrix=matrix)
    with torch.no_grad():  # no gradient asked for: fine
        function(*args, transform_matrix=matrix)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_line_length_must_fit_the_lines(backend, kind):
    """A length of 2m or 2m + 1 has m + 1 rfft samples; any other is an error."""
    ndim = LINE_KINDS[kind]["ndim"]
    lines = random_lines_rfft(N_POSES)  # SIDELENGTH // 2 + 1 samples
    args = (lines, (SIDELENGTH,) * ndim, random_directions(N_POSES, ndim, seed=4))
    insert = line_function(backend, "insert", kind)
    insert(*args, line_length=SIDELENGTH + 1)
    with pytest.raises(ValueError, match="line_length"):
        insert(*args, line_length=SIDELENGTH + 2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backprojection_says_that_images_must_be_square(backend):
    """The message used to be about ``image_rfft``, which the caller never saw."""
    with pytest.raises(ValueError, match=r"images must be square.*\(2, 12, 10\)"):
        backend.backproject_2d_to_3d(
            torch.zeros(2, 12, 10), torch.eye(3).expand(2, 3, 3)
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_multichannel_weights_of_the_wrong_rank_raise_a_value_error(backend):
    """They used to fail in a transpose, with an IndexError."""
    slices = torch.zeros(2, 3, 8, 5, dtype=torch.complex64)
    lines = torch.zeros(2, 3, 5, dtype=torch.complex64)
    rotations = torch.eye(3).expand(2, 3, 3)

    with pytest.raises(ValueError, match="weights must have the shape of image_rfft"):
        backend.insert_central_slices_rfft_3d_multichannel(
            slices, (8, 8, 8), rotations, weights=torch.ones(5)
        )
    with pytest.raises(ValueError, match="weights must have the shape of lines"):
        backend.insert_central_lines_rfft_3d_multichannel(
            lines, (8, 8, 8), rotations[:, 0], weights=torch.ones(5)
        )
    with pytest.raises(ValueError, match="weights must have the shape of lines"):
        backend.insert_central_lines_rfft_2d_multichannel(
            lines, (8, 8), rotations[:, 0, :2], weights=torch.ones(5)
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_rotation_matrices_take_no_leading_dims(backend, cube, device):
    # the poses are (b, 3, 3): one batch dimension, no arbitrary leading ones
    rotation_matrices = torch.rand((4, 5, 3, 3), device=device)
    with pytest.raises(ValueError, match=r"rotation_matrices .* leading batch of 4"):
        backend.project_3d_to_2d(
            volume=cube.to(device), rotation_matrices=rotation_matrices
        )
