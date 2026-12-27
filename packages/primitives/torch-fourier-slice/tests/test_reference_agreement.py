"""Every backend on every device against the torch reference on the CPU.

The Mojo kernels (on the CPU, CUDA and MPS) and the torch reference on a GPU must
give the reference's values and gradients, case by case: the central slices, the
central lines and the real-space layer, with shifts, magnifications, an Ewald
curvature, other output sizes, odd sizes, weights and several channels.
"""

import pytest
import torch
from _fourier_cases import (
    EXTRACTION_CASES,
    INSERTION_CASES,
    LINE_KINDS,
    MAGNIFICATION,
    MATRIX_GRADIENT_CASES,
    MATRIX_TARGETS,
    N_CHANNELS,
    N_POSES,
    ODD_SIDES,
    SIDELENGTH,
    VOLUME_SHAPE,
    array_shape_kwargs,
    extraction_inputs,
    gradients_of,
    insertion_inputs,
    line_case_kwargs,
    line_extraction_inputs,
    line_function,
    line_insertion_inputs,
    line_name,
    matrix_gradient_inputs,
    random_directions,
    random_image_rfft,
    random_line_weights,
    random_lines_rfft,
    random_rfft,
    random_rotations,
    random_shifts,
    random_volume_rfft,
)
from _ops import MOJO, MOJO_BACKEND, assert_close, requires_mojo

from torch_fourier_slice import reference

# (backend, device) under test, each skipped with the reason where it can't run
IMPLEMENTATIONS = [
    pytest.param(("mojo", "cpu"), marks=requires_mojo, id="mojo-cpu"),
    pytest.param(("mojo", "cuda"), marks=MOJO.requires("cuda"), id="mojo-cuda"),
    pytest.param(("mojo", "mps"), marks=MOJO.requires("mps"), id="mojo-mps"),
    pytest.param(
        ("reference", "cuda"),
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device"
        ),
        id="reference-cuda",
    ),
    pytest.param(
        ("reference", "mps"),
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="no MPS device"
        ),
        id="reference-mps",
    ),
]


def _to(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_to(v, device) for v in value)
    return value


def _on(implementation, name):
    """``name`` of ``implementation``: its inputs moved to the device, its outputs
    checked to be there and moved back to the CPU, differentiably."""
    backend, device = implementation
    function = getattr(MOJO_BACKEND if backend == "mojo" else reference, name)

    def call(*args, **kwargs):
        args = [_to(a, device) for a in args]
        kwargs = {k: _to(v, device) for k, v in kwargs.items()}
        outputs = function(*args, **kwargs)
        for output in outputs if isinstance(outputs, tuple) else (outputs,):
            assert output.device.type == device, (name, output.device)
        return _to(outputs, "cpu")

    return call


def _rtol(implementation, rtol):
    """A GPU sums in another order than the CPU: ten times the tolerance there."""
    return rtol if implementation[1] == "cpu" else 10 * rtol


def _assert_gradients_match(implementation, function, other, inputs, kwargs, groups):
    """Gradients agree for each ``output_index -> input names`` in ``groups``."""
    for output_index, names in groups.items():
        actual = gradients_of(function, inputs, kwargs, output_index)
        expected = gradients_of(other, inputs, kwargs, output_index)
        for name in names:
            assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("case", EXTRACTION_CASES)
def test_extract_slices_agree(implementation, case, interpolation):
    args = (random_volume_rfft(), random_rotations(N_POSES, seed=4))
    kwargs = {**EXTRACTION_CASES[case], "interpolation": interpolation}
    assert_close(
        reference.extract_central_slices_rfft_3d(*args, **kwargs),
        _on(implementation, "extract_central_slices_rfft_3d")(*args, **kwargs),
        rtol=_rtol(implementation, 1e-5),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_extract_slices_multichannel_agree(implementation):
    args = (
        random_volume_rfft(N_CHANNELS),
        random_rotations(N_POSES, seed=4, batch=(N_CHANNELS,)),
    )
    kwargs = {
        "shifts_2d": random_shifts(N_CHANNELS, N_POSES, 2),
        "interpolation": "cubic",
    }
    assert_close(
        reference.extract_central_slices_rfft_3d_multichannel(*args, **kwargs),
        _on(implementation, "extract_central_slices_rfft_3d_multichannel")(
            *args, **kwargs
        ),
        rtol=_rtol(implementation, 1e-5),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("case", INSERTION_CASES)
def test_insert_slices_agree(implementation, case, interpolation):
    options = dict(INSERTION_CASES[case])
    volume_shape = options.pop("volume_shape", VOLUME_SHAPE)
    args = (random_image_rfft(N_POSES), volume_shape, random_rotations(N_POSES, seed=4))
    kwargs = {**options, "interpolation": interpolation}
    volume, weights = reference.insert_central_slices_rfft_3d(*args, **kwargs)
    mojo_volume, mojo_weights = _on(implementation, "insert_central_slices_rfft_3d")(
        *args, **kwargs
    )
    assert_close(volume, mojo_volume, rtol=_rtol(implementation, 1e-5))
    assert_close(weights, mojo_weights, rtol=_rtol(implementation, 1e-5))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_insert_slices_multichannel_agree(implementation):
    args = (
        random_image_rfft(N_POSES, N_CHANNELS),
        VOLUME_SHAPE,
        random_rotations(N_POSES, seed=4, batch=(N_CHANNELS,)),
    )
    kwargs = {
        "weights": torch.rand(N_POSES, N_CHANNELS, SIDELENGTH, SIDELENGTH // 2 + 1),
        "shifts_3d": random_shifts(N_CHANNELS, N_POSES, 3),
        "interpolation": "cubic",
    }
    volume, weights = reference.insert_central_slices_rfft_3d_multichannel(
        *args, **kwargs
    )
    mojo_volume, mojo_weights = _on(
        implementation, "insert_central_slices_rfft_3d_multichannel"
    )(*args, **kwargs)
    assert_close(volume, mojo_volume, rtol=_rtol(implementation, 1e-5))
    assert_close(weights, mojo_weights, rtol=_rtol(implementation, 1e-5))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_extract_slices_gradients_agree(implementation, interpolation):
    inputs = extraction_inputs()
    kwargs = {"interpolation": interpolation}
    expected = gradients_of(
        _on(implementation, "extract_central_slices_rfft_3d"), inputs, kwargs
    )
    actual = gradients_of(reference.extract_central_slices_rfft_3d, inputs, kwargs)
    for name in inputs:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_extract_slices_gradients_agree_with_smaller_output(
    implementation, interpolation
):
    """With slices smaller than the volume, every gradient keeps the forward's
    Nyquist cutoff (in slice pixels)."""
    inputs = extraction_inputs()
    kwargs = {"output_shape": (10, 10), "interpolation": interpolation}
    expected = gradients_of(
        _on(implementation, "extract_central_slices_rfft_3d"), inputs, kwargs
    )
    actual = gradients_of(reference.extract_central_slices_rfft_3d, inputs, kwargs)
    for name in inputs:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("output_index", [0, 1])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_insert_slices_gradients_agree_into_larger_volume(
    implementation, interpolation, output_index
):
    """Likewise for an insertion into a volume larger than the slices."""
    inputs = insertion_inputs()
    kwargs = {"volume_shape": (2 * SIDELENGTH,) * 3, "interpolation": interpolation}
    function, mojo_function = (
        reference.insert_central_slices_rfft_3d,
        _on(implementation, "insert_central_slices_rfft_3d"),
    )
    actual = gradients_of(function, inputs, kwargs, output_index)
    expected = gradients_of(mojo_function, inputs, kwargs, output_index)
    # the data volume depends on all inputs but the weights, the weight volume on
    # the weights and the rotations
    names = ["weights", "rotation_matrices"] if output_index else list(inputs)[:-1]
    for name in names:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_insert_slices_gradients_agree(implementation, interpolation, weighted):
    inputs = insertion_inputs(weighted)
    kwargs = {"volume_shape": VOLUME_SHAPE, "interpolation": interpolation}
    function, mojo_function = (
        reference.insert_central_slices_rfft_3d,
        _on(implementation, "insert_central_slices_rfft_3d"),
    )
    # the data volume depends on the slices, the rotations and the shifts
    actual = gradients_of(function, inputs, kwargs, output_index=0)
    expected = gradients_of(mojo_function, inputs, kwargs, output_index=0)
    for name in ("image_rfft", "rotation_matrices", "shifts_2d", "shifts_3d"):
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))
    # the weight volume on the weights (and the rotations: see below)
    if weighted:
        actual = gradients_of(function, inputs, kwargs, output_index=1)
        expected = gradients_of(mojo_function, inputs, kwargs, output_index=1)
        assert_close(
            actual["weights"], expected["weights"], rtol=_rtol(implementation, 1e-4)
        )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_insert_slices_weight_volume_rotation_gradient_agree(
    implementation, interpolation, weighted
):
    """The weights are splatted at the rotated positions, so the weight volume
    has a rotation gradient too, unit weights included."""
    inputs = insertion_inputs(weighted)
    kwargs = {"volume_shape": VOLUME_SHAPE, "interpolation": interpolation}
    actual = gradients_of(
        reference.insert_central_slices_rfft_3d, inputs, kwargs, output_index=1
    )
    expected = gradients_of(
        _on(implementation, "insert_central_slices_rfft_3d"),
        inputs,
        kwargs,
        output_index=1,
    )
    assert_close(
        actual["rotation_matrices"],
        expected["rotation_matrices"],
        rtol=_rtol(implementation, 1e-4),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_magnified_slices_gradients_agree(implementation, interpolation):
    """The pose, shift, data and weight gradients with a magnification."""
    kwargs = {
        "transform_matrix": MAGNIFICATION,
        "interpolation": interpolation,
        "apply_ewald_curvature": True,
        "ewald_px_size": 0.1,
    }
    inputs = extraction_inputs()
    expected = gradients_of(
        _on(implementation, "extract_central_slices_rfft_3d"), inputs, kwargs
    )
    actual = gradients_of(reference.extract_central_slices_rfft_3d, inputs, kwargs)
    for name in inputs:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))

    inputs = insertion_inputs()
    kwargs = {"volume_shape": VOLUME_SHAPE, **kwargs}
    functions = (
        reference.insert_central_slices_rfft_3d,
        _on(implementation, "insert_central_slices_rfft_3d"),
    )
    for output_index, names in (
        (0, list(inputs)[:-1]),
        (1, ["weights", "rotation_matrices"]),
    ):
        actual = gradients_of(functions[0], inputs, kwargs, output_index)
        expected = gradients_of(functions[1], inputs, kwargs, output_index)
        for name in names:
            assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("matrix", MATRIX_GRADIENT_CASES)
@pytest.mark.parametrize("sidelength", [16, 15])
@pytest.mark.parametrize("target", MATRIX_TARGETS)
def test_transform_matrix_gradient_agree(
    implementation, target, sidelength, matrix, interpolation
):
    """Every gradient, the matrix's included, at the default cutoff."""
    inputs, kwargs = matrix_gradient_inputs(target, sidelength)
    inputs["transform_matrix"] = MATRIX_GRADIENT_CASES[matrix]
    kwargs = {
        **kwargs,
        "interpolation": interpolation,
        "apply_ewald_curvature": True,
        "ewald_px_size": 0.1,
    }
    expected = gradients_of(getattr(reference, target), inputs, kwargs)
    actual = gradients_of(_on(implementation, target), inputs, kwargs)
    for name in inputs:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("output_shape", [None, (10, 10), (24, 24)])
def test_transform_matrix_gradient_agree_multichannel(implementation, output_shape):
    """Per-volume poses and resampled slices sum the poses' parts alike."""
    inputs = {
        "volume_rfft": random_volume_rfft(N_CHANNELS),
        "rotation_matrices": random_rotations(N_POSES, seed=4, batch=(N_CHANNELS,)),
        "transform_matrix": MATRIX_GRADIENT_CASES["shear"],
    }
    kwargs = {"output_shape": output_shape, "interpolation": "cubic"}
    name = "extract_central_slices_rfft_3d_multichannel"
    expected = gradients_of(getattr(reference, name), inputs, kwargs)
    actual = gradients_of(_on(implementation, name), inputs, kwargs)
    for key in inputs:
        assert_close(actual[key], expected[key], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("output_index", [0, 1, None])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("volume_side", [SIDELENGTH, 24])
def test_insert_transform_matrix_gradient_agree_multichannel(
    implementation, volume_side, weighted, output_index
):
    """The matrix's gradient through the data volume, the weight volume and both,
    with per-volume poses and shifts, unit weights and oversampling included."""
    inputs = {
        "image_rfft": random_image_rfft(N_POSES, N_CHANNELS),
        "rotation_matrices": random_rotations(N_POSES, seed=4, batch=(N_CHANNELS,)),
        "shifts_2d": random_shifts(N_CHANNELS, N_POSES, 2),
        "shifts_3d": random_shifts(N_CHANNELS, N_POSES, 3),
        "transform_matrix": MATRIX_GRADIENT_CASES["shear"],
    }
    if weighted:
        inputs["weights"] = random_line_weights(N_POSES, N_CHANNELS, SIDELENGTH)
    kwargs = {"volume_shape": (volume_side,) * 3, "interpolation": "cubic"}
    name = "insert_central_slices_rfft_3d_multichannel"
    expected = gradients_of(getattr(reference, name), inputs, kwargs, output_index)
    actual = gradients_of(_on(implementation, name), inputs, kwargs, output_index)
    assert_close(
        actual["transform_matrix"],
        expected["transform_matrix"],
        rtol=_rtol(implementation, 1e-4),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_project_and_backproject_agree(implementation, interpolation):
    generator = torch.Generator().manual_seed(5)
    volume = torch.randn((SIDELENGTH,) * 3, generator=generator)
    rotations = random_rotations(N_POSES, seed=4)
    kwargs = {"shifts_2d": random_shifts(N_POSES, 2), "interpolation": interpolation}
    images = _on(implementation, "project_3d_to_2d")(volume, rotations, **kwargs)
    assert_close(
        reference.project_3d_to_2d(volume, rotations, **kwargs),
        images,
        rtol=_rtol(implementation, 1e-5),
    )
    assert_close(
        reference.backproject_2d_to_3d(images, rotations, **kwargs),
        _on(implementation, "backproject_2d_to_3d")(images, rotations, **kwargs),
        rtol=_rtol(implementation, 1e-5),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_backproject_multichannel_agree(implementation):
    generator = torch.Generator().manual_seed(5)
    images = torch.randn(
        N_POSES, N_CHANNELS, SIDELENGTH, SIDELENGTH, generator=generator
    )
    rotations = random_rotations(N_POSES, seed=4, batch=(N_CHANNELS,))
    kwargs = {
        "shifts_2d": random_shifts(N_CHANNELS, N_POSES, 2),
        "interpolation": "cubic",
    }
    name = "backproject_2d_to_3d_multichannel"
    function, other = getattr(reference, name), _on(implementation, name)
    assert_close(
        function(images, rotations, **kwargs),
        other(images, rotations, **kwargs),
        rtol=_rtol(implementation, 1e-5),
    )
    inputs = {
        "images": images,
        "rotation_matrices": rotations,
        "transform_matrix": MATRIX_GRADIENT_CASES["shear"],
    }
    expected = gradients_of(function, inputs, kwargs)
    actual = gradients_of(other, inputs, kwargs)
    for key in inputs:
        assert_close(actual[key], expected[key], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_backproject_gradients_agree(implementation, interpolation):
    """``backproject_2d_to_3d`` divides by the weight volume, so its rotation
    gradient also goes through the weight volume's pose dependence."""
    generator = torch.Generator().manual_seed(5)
    inputs = {
        "images": torch.randn(N_POSES, SIDELENGTH, SIDELENGTH, generator=generator),
        "rotation_matrices": random_rotations(N_POSES, seed=4),
        "shifts_2d": random_shifts(N_POSES, 2),
    }
    kwargs = {"interpolation": interpolation}
    actual = gradients_of(reference.backproject_2d_to_3d, inputs, kwargs)
    expected = gradients_of(_on(implementation, "backproject_2d_to_3d"), inputs, kwargs)
    for name in inputs:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("sidelength", [SIDELENGTH, SIDELENGTH - 1])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_project_2d_to_1d_agree(implementation, interpolation, sidelength):
    """Values and gradients w.r.t. the image, the directions and the shifts."""
    generator = torch.Generator().manual_seed(5)
    directions = torch.randn(N_POSES, 2, generator=generator)
    inputs = {
        "image": torch.randn(sidelength, sidelength, generator=generator),
        "directions": directions / directions.norm(dim=-1, keepdim=True),
        "shifts_2d": random_shifts(N_POSES, 2),
    }
    kwargs = {"interpolation": interpolation}
    assert_close(
        reference.project_2d_to_1d(**inputs, **kwargs),
        _on(implementation, "project_2d_to_1d")(**inputs, **kwargs),
        rtol=_rtol(implementation, 1e-5),
    )
    actual = gradients_of(reference.project_2d_to_1d, inputs, kwargs)
    expected = gradients_of(_on(implementation, "project_2d_to_1d"), inputs, kwargs)
    for name in inputs:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))

    images = torch.randn(N_CHANNELS, sidelength, sidelength, generator=generator)
    assert_close(
        reference.project_2d_to_1d_multichannel(images, inputs["directions"]),
        _on(implementation, "project_2d_to_1d_multichannel")(
            images, inputs["directions"]
        ),
        rtol=_rtol(implementation, 1e-5),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize(
    "case",
    ["plain", "shifts", "output_length", "oversampled", "fftfreq_max"],
)
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_extract_lines_agree(implementation, kind, case, interpolation):
    ndim = LINE_KINDS[kind]["ndim"]
    args = (LINE_KINDS[kind]["array"](), random_directions(N_POSES, ndim, seed=4))
    kwargs = {**line_case_kwargs(kind, case), "interpolation": interpolation}
    assert_close(
        line_function(reference, "extract", kind)(*args, **kwargs),
        _on(implementation, line_name("extract", kind))(*args, **kwargs),
        rtol=_rtol(implementation, 1e-5),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_extract_lines_multichannel_agree(implementation, kind):
    ndim, shifts = LINE_KINDS[kind]["ndim"], LINE_KINDS[kind]["shifts"]
    args = (
        LINE_KINDS[kind]["array"](N_CHANNELS),
        random_directions(N_POSES, ndim, seed=4, batch=(N_CHANNELS,)),
    )
    kwargs = {
        shifts: random_shifts(N_CHANNELS, N_POSES, ndim),
        "interpolation": "cubic",
    }
    assert_close(
        line_function(reference, "extract", kind, True)(*args, **kwargs),
        _on(implementation, line_name("extract", kind, True))(*args, **kwargs),
        rtol=_rtol(implementation, 1e-5),
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize(
    "case",
    [
        "plain",
        "weights",
        "shifts",
        "oversampling_2",
        "oversampling_1.5",
        "fftfreq_max",
    ],
)
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_insert_lines_agree(implementation, kind, case, interpolation):
    ndim = LINE_KINDS[kind]["ndim"]
    sidelength = {"oversampling_2": 2 * SIDELENGTH, "oversampling_1.5": 24}.get(
        case, SIDELENGTH
    )
    args = (
        random_lines_rfft(N_POSES),
        (sidelength,) * ndim,
        random_directions(N_POSES, ndim, 4),
    )
    if case == "weights":
        options = {"weights": random_line_weights(N_POSES)}
    elif case.startswith("oversampling"):
        options = {}
    else:
        options = line_case_kwargs(kind, case)
    kwargs = {**options, "interpolation": interpolation}
    data, weights = line_function(reference, "insert", kind)(*args, **kwargs)
    mojo_data, mojo_weights = _on(implementation, line_name("insert", kind))(
        *args, **kwargs
    )
    assert_close(data, mojo_data, rtol=_rtol(implementation, 1e-5))
    assert_close(weights, mojo_weights, rtol=_rtol(implementation, 1e-5))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_insert_lines_multichannel_agree(implementation, kind):
    ndim, shifts = LINE_KINDS[kind]["ndim"], LINE_KINDS[kind]["shifts"]
    args = (
        random_lines_rfft(N_POSES, N_CHANNELS),
        (SIDELENGTH,) * ndim,
        random_directions(N_POSES, ndim, seed=4, batch=(N_CHANNELS,)),
    )
    kwargs = {
        "weights": random_line_weights(N_POSES, N_CHANNELS),
        shifts: random_shifts(N_CHANNELS, N_POSES, ndim),
        "interpolation": "cubic",
    }
    data, weights = line_function(reference, "insert", kind, True)(*args, **kwargs)
    mojo_data, mojo_weights = _on(implementation, line_name("insert", kind, True))(
        *args, **kwargs
    )
    assert_close(data, mojo_data, rtol=_rtol(implementation, 1e-5))
    assert_close(weights, mojo_weights, rtol=_rtol(implementation, 1e-5))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_extract_lines_gradients_agree(implementation, kind, interpolation):
    inputs = line_extraction_inputs(kind)
    kwargs = {"interpolation": interpolation}
    actual = gradients_of(line_function(reference, "extract", kind), inputs, kwargs)
    expected = gradients_of(
        _on(implementation, line_name("extract", kind)), inputs, kwargs
    )
    for name in inputs:
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_insert_lines_gradients_agree(implementation, kind, interpolation, weighted):
    inputs = line_insertion_inputs(kind, weighted)
    kwargs = {**array_shape_kwargs(kind), "interpolation": interpolation}
    function = line_function(reference, "insert", kind)
    mojo_function = _on(implementation, line_name("insert", kind))
    # the data depends on the lines, the directions and the shifts
    actual = gradients_of(function, inputs, kwargs, output_index=0)
    expected = gradients_of(mojo_function, inputs, kwargs, output_index=0)
    for name in ("lines", "directions", LINE_KINDS[kind]["shifts"]):
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))
    # the weights, unit ones included, are splatted along the directions too
    actual = gradients_of(function, inputs, kwargs, output_index=1)
    expected = gradients_of(mojo_function, inputs, kwargs, output_index=1)
    for name in ("weights", "directions") if weighted else ("directions",):
        assert_close(actual[name], expected[name], rtol=_rtol(implementation, 1e-4))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("sides", ODD_SIDES.values(), ids=ODD_SIDES.keys())
def test_odd_slices_agree(implementation, sides, interpolation):
    """Values and gradients of slices cut from and inserted into odd arrays."""
    side, proj_side = sides
    poses = {
        "rotation_matrices": random_rotations(N_POSES, seed=4),
        "shifts_2d": random_shifts(N_POSES, 2),
        "shifts_3d": random_shifts(N_POSES, 3),
    }
    inputs = {"volume_rfft": random_rfft((side,) * 3, 3, seed=0), **poses}
    kwargs = {"output_shape": (proj_side,) * 2, "interpolation": interpolation}
    functions = (
        reference.extract_central_slices_rfft_3d,
        _on(implementation, "extract_central_slices_rfft_3d"),
    )
    assert_close(
        *(f(**inputs, **kwargs) for f in functions), rtol=_rtol(implementation, 1e-5)
    )
    _assert_gradients_match(
        implementation, *functions, inputs, kwargs, {None: list(inputs)}
    )

    generator = torch.Generator().manual_seed(9)
    inputs = {
        "image_rfft": random_rfft((N_POSES, proj_side, proj_side), 2, seed=1),
        **poses,
        "weights": torch.rand(
            N_POSES, proj_side, proj_side // 2 + 1, generator=generator
        ),
    }
    kwargs = {"volume_shape": (side,) * 3, "interpolation": interpolation}
    functions = (
        reference.insert_central_slices_rfft_3d,
        _on(implementation, "insert_central_slices_rfft_3d"),
    )
    (data, weights), (mojo_data, mojo_weights) = (
        f(**inputs, **kwargs) for f in functions
    )
    assert_close(data, mojo_data, rtol=_rtol(implementation, 1e-5))
    assert_close(weights, mojo_weights, rtol=_rtol(implementation, 1e-5))
    groups = {0: list(inputs)[:-1], 1: ["weights", "rotation_matrices"]}
    _assert_gradients_match(implementation, *functions, inputs, kwargs, groups)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("sides", ODD_SIDES.values(), ids=ODD_SIDES.keys())
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_odd_lines_agree(implementation, kind, sides, interpolation):
    """Values and gradients of lines of odd length, or of odd arrays."""
    side, line_length = sides
    ndim, shifts = LINE_KINDS[kind]["ndim"], LINE_KINDS[kind]["shifts"]
    poses = {
        "directions": random_directions(N_POSES, ndim, seed=4),
        shifts: random_shifts(N_POSES, ndim),
    }
    array_name = "volume_rfft" if kind == "3d" else "image_rfft"
    inputs = {array_name: random_rfft((side,) * ndim, ndim, seed=0), **poses}
    kwargs = {"output_length": line_length, "interpolation": interpolation}
    functions = tuple(
        f
        for f in (
            line_function(reference, "extract", kind),
            _on(implementation, line_name("extract", kind)),
        )
    )
    assert_close(
        *(f(**inputs, **kwargs) for f in functions), rtol=_rtol(implementation, 1e-5)
    )
    _assert_gradients_match(
        implementation, *functions, inputs, kwargs, {None: list(inputs)}
    )

    generator = torch.Generator().manual_seed(9)
    inputs = {
        "lines": random_rfft((N_POSES, line_length), 1, seed=1),
        **poses,
        "weights": torch.rand(N_POSES, line_length // 2 + 1, generator=generator),
    }
    kwargs = {
        **array_shape_kwargs(kind, side),
        "line_length": line_length,
        "interpolation": interpolation,
    }
    functions = tuple(
        f
        for f in (
            line_function(reference, "insert", kind),
            _on(implementation, line_name("insert", kind)),
        )
    )
    (data, weights), (mojo_data, mojo_weights) = (
        f(**inputs, **kwargs) for f in functions
    )
    assert_close(data, mojo_data, rtol=_rtol(implementation, 1e-5))
    assert_close(weights, mojo_weights, rtol=_rtol(implementation, 1e-5))
    groups = {0: list(inputs)[:-1], 1: ["weights", "directions"]}
    _assert_gradients_match(implementation, *functions, inputs, kwargs, groups)
