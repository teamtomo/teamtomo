"""The torch reference backend against the Mojo kernels.

``torch_fourier_slice.reference`` implements the API in plain torch, and
``torch_fourier_slice`` falls back to it without the Mojo kernels. These pin that
the two have the same signatures, give the same values and the same gradients,
and that the fallback happens, for the central slices, the central lines and the
real-space layer.
"""

import inspect
import subprocess
import sys

import pytest
import torch
from _classic import project_2d_to_1d as canonical_project_2d_to_1d
from _classic import project_3d_to_2d as canonical_project_3d_to_2d
from _fourier_cases import (
    LINE_KINDS,
    MAGNIFICATION,
    MATRIX_GRADIENT_CASES,
    N_POSES,
    SIDELENGTH,
    VOLUME_SHAPE,
    array_shape_kwargs,
    extraction_inputs,
    gradients_of,
    insertion_inputs,
    line_extraction_inputs,
    line_function,
    line_insertion_inputs,
    linear_loss,
    matrix_gradient_inputs,
    random_directions,
    random_image_rfft,
    random_lines_rfft,
    random_rotations,
    random_volume_rfft,
)
from _ops import BACKENDS, assert_close

from torch_fourier_slice import (
    backproject,
    extraction,
    insertion,
    project,
    reference,
)

MOJO_MODULES = (extraction, insertion, project, backproject)


def _mojo(name):
    """The Mojo implementation of a public function, even when falling back."""
    for module in MOJO_MODULES:
        if hasattr(module, name):
            return getattr(module, name)
    raise AssertionError(f"no Mojo implementation of {name}")


def test_reference_signatures_match_mojo():
    for name in reference.__all__:
        assert inspect.signature(getattr(reference, name)) == inspect.signature(
            _mojo(name)
        ), name


def test_fftfreq_max_defaults_to_nyquist():
    """Every cutoff defaults to 0.5; ``None`` keeps every frequency, as in the
    canonical layer. (The signatures above pin the Mojo functions to these.)"""
    defaults = {
        name: parameter.default
        for name in reference.__all__
        if (
            parameter := inspect.signature(getattr(reference, name)).parameters.get(
                "fftfreq_max"
            )
        )
    }
    assert defaults
    assert all(default == 0.5 for default in defaults.values()), defaults


def test_falls_back_to_torch_without_mojo():
    """Where the mojo package isn't installed, every function runs on the torch
    backend, silently: that is the normal state of such a platform."""
    code = (
        "import sys, warnings\n"
        "warnings.simplefilter('error')\n"
        "sys.modules['mojo'] = None\n"  # make `import mojo` fail
        "import torch\n"
        "import torch_fourier_slice as tfs\n"
        "assert not tfs.mojo_kernels_available()\n"
        "volume = torch.randn(8, 8, 8)\n"
        "rotations = torch.eye(3)[None]\n"
        "images = tfs.project_3d_to_2d(volume, rotations)\n"
        "expected = tfs.reference.project_3d_to_2d(volume, rotations)\n"
        "assert torch.equal(images, expected)\n"
        "try:\n"
        "    with tfs.use_backend('mojo'):\n"
        "        tfs.project_3d_to_2d(volume, rotations)\n"
        "except RuntimeError as error:\n"
        "    assert 'mojo and max' in str(error), error\n"
        "else:\n"
        "    raise AssertionError('the mojo backend must raise without mojo')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "matrix", [torch.eye(3), torch.zeros(2, 2)], ids=["not-2x2", "singular"]
)
def test_transform_matrix_must_be_an_invertible_2x2(matrix):
    with pytest.raises(ValueError, match="transform_matrix"):
        reference.extract_central_slices_rfft_3d(
            random_volume_rfft(),
            random_rotations(N_POSES, seed=4),
            transform_matrix=matrix,
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("matrix", MATRIX_GRADIENT_CASES)
@pytest.mark.parametrize("sidelength", [16, 15])
@pytest.mark.parametrize(
    "target", ["extract_central_slices_rfft_3d", "project_3d_to_2d"]
)
def test_transform_matrix_gradient_matches_finite_differences(
    target, sidelength, matrix, backend
):
    """The matrix gradient against central differences, entry by entry.

    Tricubic, and cut at 0.4 cycles/pixel so that, for these matrices near the
    identity, every sample stays inside the Nyquist box: a sample crossing its
    edge reads 0 on the other side, a jump that differences see and the
    gradient (rightly) doesn't. With the Ewald curvature on, whose offset moves
    with the magnified coordinate.
    """
    function = getattr(backend, target)
    inputs = matrix_gradient_inputs(target, sidelength)
    kwargs = {
        "interpolation": "cubic",
        "fftfreq_max": 0.4,
        "apply_ewald_curvature": True,
        "ewald_px_size": 0.1,
    }

    def loss(transform_matrix):
        output = function(**inputs, transform_matrix=transform_matrix, **kwargs)
        return linear_loss(output)

    matrix = MATRIX_GRADIENT_CASES[matrix]
    leaf = matrix.clone().requires_grad_(True)
    loss(leaf).backward()
    eps = 1e-3
    finite_differences = torch.zeros(2, 2)
    with torch.no_grad():
        for i in range(2):
            for j in range(2):
                step = torch.zeros(2, 2)
                step[i, j] = eps
                difference = loss(matrix + step).double() - loss(matrix - step).double()
                finite_differences[i, j] = difference / (2 * eps)
    error = (leaf.grad - finite_differences).norm() / finite_differences.norm()
    assert error < 2e-3


def test_transform_matrix_gradient_only_when_asked():
    """A matrix that requires no grad gives the same slices and other gradients."""
    inputs = extraction_inputs()
    matrix = MATRIX_GRADIENT_CASES["shear"]
    plain = gradients_of(
        reference.extract_central_slices_rfft_3d, inputs, {"transform_matrix": matrix}
    )
    with_matrix = gradients_of(
        reference.extract_central_slices_rfft_3d,
        {**inputs, "transform_matrix": matrix},
        {},
    )
    for name in inputs:
        assert_close(with_matrix[name], plain[name], rtol=1e-6)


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


def _assert_matches_finite_differences(
    function, inputs, name, kwargs, output_index=None
):
    """Autograd agrees with central differences along random directions of ``name``.

    Tricubic interpolation is smooth enough for differences to be accurate.
    """
    grad = gradients_of(function, inputs, kwargs, output_index)[name]

    def loss(perturbed):
        output = function(**{**inputs, name: perturbed}, **kwargs)
        if output_index is not None:
            output = output[output_index]
        return linear_loss(output).item()

    generator = torch.Generator().manual_seed(7)
    eps = 1e-3
    pairs = []
    for _ in range(3):
        direction = torch.randn(inputs[name].shape, generator=generator)
        difference = loss(inputs[name] + eps * direction)
        difference -= loss(inputs[name] - eps * direction)
        pairs.append((difference / (2 * eps), (grad * direction).sum().item()))
    scale = max(abs(fd) for fd, _ in pairs)
    for finite_difference, autograd in pairs:
        assert abs(autograd - finite_difference) < 1e-2 * scale


@pytest.mark.parametrize("name", ["rotation_matrices", "shifts_2d", "shifts_3d"])
def test_reference_extraction_gradients_match_finite_differences(name):
    _assert_matches_finite_differences(
        reference.extract_central_slices_rfft_3d,
        extraction_inputs(),
        name,
        {"interpolation": "cubic"},
    )


@pytest.mark.parametrize(
    ("name", "output_index"),
    [
        ("rotation_matrices", 0),
        ("rotation_matrices", 1),
        ("shifts_2d", 0),
        ("shifts_3d", 0),
    ],
)
def test_reference_insertion_gradients_match_finite_differences(name, output_index):
    _assert_matches_finite_differences(
        reference.insert_central_slices_rfft_3d,
        insertion_inputs(),
        name,
        {"volume_shape": VOLUME_SHAPE, "interpolation": "cubic"},
        output_index,
    )


@pytest.mark.parametrize("background", [0.0, 0.3])
@pytest.mark.parametrize("sidelength", [64, 63])
def test_reference_project_2d_to_1d_matches_canonical(sidelength, background):
    """Runs without Mojo: an off-centre blob projects as the canonical function
    does, with u the first row of its active rotation R, on a background too: both
    subtract the image's edge mean before padding and add its projection back.

    The blob's exact projection is the reference for the centred case (to the
    linear interpolation's accuracy).
    """
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    angles = (
        2 * torch.pi * torch.rand(N_POSES, generator=torch.Generator().manual_seed(7))
    )
    cos, sin = angles.cos(), angles.sin()
    rotations = torch.stack(
        [torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=-2
    )

    image = torch.exp(-((yy - 4.0) ** 2 + (xx + 3.0) ** 2) / 18.0) + background
    assert_close(
        reference.project_2d_to_1d(image, rotations[..., 0, :]),
        canonical_project_2d_to_1d(image, rotations),
        rtol=1e-5,
    )

    centred = torch.exp(-(yy**2 + xx**2) / 32.0)
    lines = reference.project_2d_to_1d(centred, rotations[..., 0, :])
    assert_close(lines, centred.sum(dim=0).expand_as(lines), rtol=1e-2)


# --- the canonical defaults: every frequency, and the edge mean -------------------


def _blob_on_background(sidelength, background, sigma=3.0):
    """An off-centre Gaussian blob on a constant background."""
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    r2 = (zz - 2.0) ** 2 + (yy + 3.0) ** 2 + (xx - 1.0) ** 2
    return torch.exp(-r2 / (2 * sigma**2)) + background


@pytest.mark.parametrize("background", [0.0, 0.3])
@pytest.mark.parametrize("sidelength", [32, 31])
@pytest.mark.parametrize("backend", BACKENDS)
def test_projection_matches_canonical_without_a_cutoff(backend, sidelength, background):
    """With ``fftfreq_max=None`` the projection is the canonical function's at its
    default, values and volume gradients, background and slice corners included.

    Both subtract the volume's edge mean before padding and add its projection
    back; without that step the background would ring against the padding.
    """
    rotations = random_rotations(N_POSES, seed=4)
    inputs = {"volume": _blob_on_background(sidelength, background)}

    def projection(volume):
        return backend.project_3d_to_2d(volume, rotations, fftfreq_max=None)

    def canonical(volume):
        return canonical_project_3d_to_2d(volume, rotations)

    assert_close(projection(**inputs), canonical(**inputs), rtol=1e-5)
    actual = gradients_of(projection, inputs, {})["volume"]
    expected = gradients_of(canonical, inputs, {})["volume"]
    assert_close(actual, expected, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_projection_cuts_the_corners(backend):
    """The default cutoff, 0.5, leaves the images' DFT corners at zero; ``None``
    keeps them."""
    d = 16
    volume = torch.randn((d,) * 3, generator=torch.Generator().manual_seed(5))
    rotations = random_rotations(N_POSES, seed=4)
    ky = torch.fft.fftfreq(d)[:, None]
    kx = torch.fft.rfftfreq(d)[None, :]
    corners = ky**2 + kx**2 > 0.25

    def corner_spectrum(**kwargs):
        images = backend.project_3d_to_2d(volume, rotations, pad_factor=1.0, **kwargs)
        return torch.fft.rfftn(torch.fft.ifftshift(images, dim=(-2, -1)))[..., corners]

    scale = torch.fft.rfftn(volume).abs().max()
    assert corner_spectrum().abs().max() < 1e-4 * scale
    assert corner_spectrum(fftfreq_max=None).abs().max() > 1e-2 * scale


@pytest.mark.parametrize("backend", BACKENDS)
def test_multichannel_projection_takes_each_channel_edge_mean(backend):
    """Each channel's own background is subtracted and added back."""
    d = 24
    volumes = torch.stack(
        [_blob_on_background(d, background) for background in (0.0, 0.3, -0.2)]
    )
    rotations = random_rotations(N_POSES, seed=4)
    stacked = backend.project_3d_to_2d_multichannel(volumes, rotations)
    for i, volume in enumerate(volumes):
        assert_close(
            stacked[:, i], backend.project_3d_to_2d(volume, rotations), rtol=1e-5
        )

    images = volumes[:, 0]
    directions = random_directions(N_POSES, 2, seed=4)
    lines = backend.project_2d_to_1d_multichannel(images, directions)
    for i, image in enumerate(images):
        assert_close(
            lines[:, i], backend.project_2d_to_1d(image, directions), rtol=1e-5
        )


@pytest.mark.parametrize("sidelength", [3, 5, 8, 9, 16, 17])
@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_projects_to_its_path_length(backend, sidelength):
    """A constant volume is all edge mean: every pixel is ``c * d``, at any pose,
    magnified or not, in boxes too small for the canonical 4-voxel shell too."""
    c = 0.7
    rotations = random_rotations(N_POSES, seed=4)
    volume = torch.full((sidelength,) * 3, c)
    expected = torch.full((N_POSES, sidelength, sidelength), c * sidelength)
    assert_close(backend.project_3d_to_2d(volume, rotations), expected, rtol=1e-6)
    assert_close(
        backend.project_3d_to_2d(volume, rotations, transform_matrix=MAGNIFICATION),
        expected,
        rtol=1e-6,
    )

    image = torch.full((sidelength,) * 2, c)
    directions = random_directions(N_POSES, 2, seed=4)
    assert_close(
        backend.project_2d_to_1d(image, directions),
        torch.full((N_POSES, sidelength), c * sidelength),
        rtol=1e-6,
    )


# --- central lines ----------------------------------------------------------------


@pytest.mark.parametrize("line_length", [SIDELENGTH, SIDELENGTH - 1])
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_lines_have_no_corners(kind, line_length):
    """A line's frequencies stop at its Nyquist, so ``fftfreq_max=None`` and the
    default 0.5 give the same lines, even and odd."""
    ndim = LINE_KINDS[kind]["ndim"]
    args = (LINE_KINDS[kind]["array"](), random_directions(N_POSES, ndim, seed=4))
    extract = line_function(reference, "extract", kind)
    default = extract(*args, output_length=line_length)
    assert torch.equal(
        default, extract(*args, output_length=line_length, fftfreq_max=None)
    )


@pytest.mark.parametrize("name", ["directions", "shifts"])
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_reference_line_extraction_gradients_match_finite_differences(kind, name):
    if name == "shifts":
        name = LINE_KINDS[kind]["shifts"]
    _assert_matches_finite_differences(
        line_function(reference, "extract", kind),
        line_extraction_inputs(kind),
        name,
        {"interpolation": "cubic"},
    )


@pytest.mark.parametrize(
    ("name", "output_index"), [("directions", 0), ("directions", 1), ("shifts", 0)]
)
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_reference_line_insertion_gradients_match_finite_differences(
    kind, name, output_index
):
    if name == "shifts":
        name = LINE_KINDS[kind]["shifts"]
    _assert_matches_finite_differences(
        line_function(reference, "insert", kind),
        line_insertion_inputs(kind),
        name,
        {**array_shape_kwargs(kind), "interpolation": "cubic"},
        output_index,
    )


# --- odd sizes ----------------------------------------------------------------


def _assert_gradients_match(function, mojo_function, inputs, kwargs, groups):
    """Gradients agree for each ``output_index -> input names`` in ``groups``."""
    for output_index, names in groups.items():
        actual = gradients_of(function, inputs, kwargs, output_index)
        expected = gradients_of(mojo_function, inputs, kwargs, output_index)
        for name in names:
            assert_close(actual[name], expected[name], rtol=1e-4)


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
