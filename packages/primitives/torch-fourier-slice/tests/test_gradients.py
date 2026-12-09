"""Every gradient of extraction, insertion and the real-space layer.

On both backends: the data gradients by the adjointness of extraction and
insertion, the pose, shift, weight, magnification and Ewald-curvature gradients
by finite differences.
"""

import pytest
import torch
from _fourier_cases import (
    MATRIX_GRADIENT_CASES,
    extraction_inputs,
    gaussian_blob,
    gradients_of,
    linear_loss,
    matrix_gradient_inputs,
    random_rotations,
)
from _ops import (
    BACKENDS,
    INSERTIONS,
    OPS,
    assert_close,
    gradients,
    op_inputs,
    run_op,
    targets_like,
)
from scipy.spatial.transform import Rotation


def _fd_ratio(loss_fn, param, eps, seed=0):
    """|autograd directional deriv / central-difference - 1| for a real param."""
    loss_fn(param).backward()
    g = param.grad.clone()
    torch.manual_seed(seed)
    direction = torch.randn_like(param)
    with torch.no_grad():
        plus = loss_fn(param.detach() + eps * direction).item()
        minus = loss_fn(param.detach() - eps * direction).item()
    fd = (plus - minus) / (2 * eps)
    pred = torch.sum(g * direction).item()
    return abs(pred) if abs(fd) < 1e-5 else abs(pred / fd - 1)


def _herm_projection(n, box, seed):
    """A physically valid (Hermitian) rfft projection stack: the rfft of a real
    image. Backprojection assumes Hermitian input (it skips the redundant rfft
    half), so shift gradients are only exact for such projections -- an arbitrary
    complex ``randn`` stack is not a valid projection and breaks that assumption.
    """
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(n, box, box, generator=g)
    return torch.fft.rfftn(img, dim=(-2, -1)).contiguous()


def _rotations(n: int, seed: int = 7) -> torch.Tensor:
    """Random rotation matrices."""
    xyz = torch.tensor(
        Rotation.random(n, random_state=seed).as_matrix(), dtype=torch.float32
    )
    return torch.flip(xyz, dims=(-2, -1)).contiguous()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_ewald_curvature_gradients(backend, interp):
    """Ewald curvature bends the slice; FD-check the now-active z-column Jacobian.

    A flat slice leaves the rotation's z-input column with zero gradient; a
    Ewald curvature gives every pixel a z-offset, so that column
    becomes active in both the forward and backprojection pose-gradient kernels.
    """
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    ewald = {"apply_ewald_curvature": True, "ewald_px_size": 0.025}
    vol = torch.randn(d, d, dh, dtype=torch.complex64)
    rot0 = random_rotations(P, 1).unsqueeze(0)
    sh0 = torch.randn(1, P, 2) * 0.5
    target = torch.randn(P, d, dh, dtype=torch.complex64)
    proj = torch.randn(P, d, dh, dtype=torch.complex64)
    data_t = torch.randn(d, d, dh, dtype=torch.complex64)

    # curvature must actually change the projection (otherwise the test is vacuous)
    flat = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=rot0,
        fftfreq_max=cut,
        interpolation=interp,
    )
    curved = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=rot0,
        fftfreq_max=cut,
        interpolation=interp,
        **ewald,
    )
    assert not torch.allclose(flat, curved, atol=1e-4)

    def proj_loss(rot, sh):
        p = backend.extract_central_slices_rfft_3d(
            vol,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation=interp,
            **ewald,
            yx_shifts=True,
        )
        return ((p - target).abs() ** 2).sum()

    def data_loss(rot):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            fftfreq_max=cut,
            interpolation=interp,
            **ewald,
        )
        return ((dvol - data_t).abs() ** 2).sum()

    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: proj_loss(r, None), rot, eps=3e-4) < 5e-2

    shift = sh0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: proj_loss(rot0, s), shift, eps=1e-3) < 3e-2

    rot_b = rot0.clone().requires_grad_(True)
    assert _fd_ratio(data_loss, rot_b, eps=3e-4) < 5e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_shifts_3d_gradients(backend, interp):
    """3D (zyx, pre-rotation) shift: forward equivalence, grads, rotation coupling."""
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    vol = torch.randn(d, d, dh, dtype=torch.complex64)
    rot0 = random_rotations(P, 1).unsqueeze(0)
    target = torch.randn(P, d, dh, dtype=torch.complex64)
    proj = _herm_projection(P, d, 1)  # Hermitian: a valid projection stack
    data_t = torch.randn(d, d, dh, dtype=torch.complex64)
    s3_0 = torch.randn(1, P, 3) * 0.5

    # at identity rotation (no oversampling) a zyx shift (0, ty, tx) applies the
    # same phase ramp to the same samples as the 2D yx shift (ty, tx).
    eye = torch.eye(3).reshape(1, 1, 3, 3).expand(1, P, 3, 3).contiguous()
    s2 = torch.randn(1, P, 2)
    s3 = torch.zeros(1, P, 3)
    s3[..., 1:] = s2
    a = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=eye,
        shifts_2d=s2,
        interpolation=interp,
        yx_shifts=True,
    )
    b = backend.extract_central_slices_rfft_3d(
        vol,
        zyx_matrices=True,
        rotation_matrices=eye,
        shifts_3d=s3,
        interpolation=interp,
        zyx_shifts=True,
    )
    assert torch.allclose(a, b, atol=1e-4)

    def proj_loss(rot, s3d):
        p = backend.extract_central_slices_rfft_3d(
            vol,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_3d=s3d,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_shifts=True,
        )
        return ((p - target).abs() ** 2).sum()

    s3v = s3_0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: proj_loss(rot0, s), s3v, eps=3e-3) < 3e-2

    # rotation grad with a 3D shift active -> exercises the coupling term, both
    # for the forward projection and (below) for the backprojection.
    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: proj_loss(r, s3_0), rot, eps=3e-4) < 5e-2

    def data_loss(rot, s3d):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_3d=s3d,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_shifts=True,
        )
        return ((dvol - data_t).abs() ** 2).sum()

    rotb = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: data_loss(r, s3_0), rotb, eps=3e-4) < 5e-2
    s3vb = s3_0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: data_loss(rot0, s), s3vb, eps=3e-3) < 3e-2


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


@pytest.mark.parametrize("backend", BACKENDS)
def test_transform_matrix_gradient_only_when_asked(
    backend,
):
    """A matrix that requires no grad gives the same slices and other gradients."""
    inputs = extraction_inputs()
    matrix = MATRIX_GRADIENT_CASES["shear"]
    plain = gradients_of(
        backend.extract_central_slices_rfft_3d, inputs, {"transform_matrix": matrix}
    )
    with_matrix = gradients_of(
        backend.extract_central_slices_rfft_3d,
        {**inputs, "transform_matrix": matrix},
        {},
    )
    for name in inputs:
        assert_close(with_matrix[name], plain[name], rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_real_space_layer_is_differentiable(backend):
    """Gradients flow through the FFTs and the gridding correction."""
    d = 24
    volume = gaussian_blob(d, sigma=3.0).requires_grad_(True)
    rotations = _rotations(4)

    backend.project_3d_to_2d(volume, rotations).pow(2).sum().backward()
    assert volume.grad is not None
    assert volume.grad.shape == (d, d, d)
    assert torch.isfinite(volume.grad).all()
    assert volume.grad.abs().sum() > 0

    images = torch.randn(4, d, d, requires_grad=True)
    backend.backproject_2d_to_3d(images, rotations).pow(2).sum().backward()
    assert images.grad is not None
    assert torch.isfinite(images.grad).all()


# ---------------------------------------------------------------------------
# every operation, every input
# ---------------------------------------------------------------------------

# the inputs every output is linear in: a finite difference of any size is exact
LINEAR_INPUTS = {"volume_rfft", "image_rfft", "lines", "weights"}
# each operation, and each insertion also without weights: its weight volume
# then holds unit weights, which depend on the poses too
FD_CASES = [pytest.param(name, True, id=name) for name in OPS] + [
    pytest.param(name, False, id=f"{name}-unweighted") for name in INSERTIONS
]


def _linear_loss(outputs, targets):
    """``sum Re[conj(output) target]`` over every output, data and weights."""
    return sum(
        (o.conj() * t).real.sum() if o.is_complex() else (o * t).sum()
        for o, t in zip(outputs, targets, strict=True)
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize(("name", "weighted"), FD_CASES)
def test_gradients_match_finite_differences(backend, name, weighted, interpolation):
    """Every gradient of every operation: the data, the weights, the poses and
    the shifts, along random directions, against central differences.

    The cutoff stays inside the Nyquist box, where a sample crossing its edge
    would read 0 on the other side: a jump the differences see and the
    gradient (rightly) doesn't.
    """
    tensors, static = op_inputs(name)
    if not weighted:
        del tensors["weights"]
    static = {**static, "interpolation": interpolation, "fftfreq_max": 0.4}
    targets = targets_like(run_op(backend, name, tensors, static))

    def loss(**changed):
        return _linear_loss(
            run_op(backend, name, {**tensors, **changed}, static), targets
        )

    grads = gradients(
        backend, name, tensors, static, lambda o: _linear_loss(o, targets)
    )
    generator = torch.Generator().manual_seed(7)
    for key, value in tensors.items():
        # linear interpolation has kinks at the integers, which a small step
        # crosses less often; its pose gradients get the tolerance they leave
        linear, kinks = key in LINEAR_INPUTS, interpolation == "linear"
        eps = 1.0 if linear else 3e-4 if kinks else 1e-3
        tolerance = 1e-4 if linear else 5e-2 if kinks else 1e-2
        pairs = []
        for _ in range(3):
            step = eps * torch.randn(
                value.shape, dtype=value.dtype, generator=generator
            )
            with torch.no_grad():
                finite = loss(**{key: value + step}) - loss(**{key: value - step})
            # both twice the derivative along `step`
            autograd = 2 * (grads[key].conj() * step).real.sum()
            pairs.append((finite.item(), autograd.item()))
        scale = max(abs(finite) for finite, _ in pairs)
        for finite, autograd in pairs:
            assert abs(autograd - finite) <= tolerance * scale, (key, pairs)
