"""Every gradient of extraction, insertion and the real-space layer.

On both backends: the data gradients by the adjointness of extraction and
insertion, the pose, shift, weight, magnification and Ewald-curvature gradients
by finite differences.
"""

import pytest
import torch
from _fourier_cases import (
    LINE_KINDS,
    MATRIX_GRADIENT_CASES,
    VOLUME_SHAPE,
    array_shape_kwargs,
    extraction_inputs,
    gaussian_blob,
    gradients_of,
    hermitian_lines,
    insertion_inputs,
    line_extraction_inputs,
    line_function,
    line_insertion_inputs,
    linear_loss,
    matrix_gradient_inputs,
    random_directions,
    random_directions_3d,
    random_rotations,
)
from _ops import BACKENDS, assert_close
from scipy.spatial.transform import Rotation


def _linear_grad_ratio_ok(loss_fn, param, n=4, scale=0.05, tol=2e-2):
    """For an R-linear loss, the autograd grad must predict the loss change exactly."""
    L = loss_fn(param)
    L.backward()
    g = param.grad.clone()
    torch.manual_seed(123)
    ok = True
    for _ in range(n):
        delta = torch.randn_like(param) * scale
        with torch.no_grad():
            dA = (loss_fn(param.detach() + delta) - L.detach()).item()
        dP = torch.real(torch.sum(torch.conj(g) * delta)).item()
        ok = ok and (dA == 0 or abs(dP / dA - 1) < tol)
    return ok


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


def _rotations(n: int, seed: int = 7) -> torch.Tensor:
    """Random rotation matrices."""
    xyz = torch.tensor(
        Rotation.random(n, random_state=seed).as_matrix(), dtype=torch.float32
    )
    return torch.flip(xyz, dims=(-2, -1)).contiguous()


@pytest.mark.parametrize("backend", BACKENDS)
def test_forward_projection_gradient(backend):
    """Autograd grad of the forward projection (adjoint scatter) is exact."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    rot = torch.tensor(
        Rotation.random(5, random_state=1).as_matrix(), dtype=torch.float32
    ).unsqueeze(0)
    cut = 0.25  # interior samples (avoids the boundary clamp/drop asymmetry)
    w = torch.randn(1, 5, d, d // 2 + 1, dtype=torch.complex64)

    def loss(rec):
        proj = backend.extract_central_slices_rfft_3d(
            rec, zyx_matrices=True, rotation_matrices=rot, fftfreq_max=cut
        )
        return torch.real(torch.sum(torch.conj(w) * proj))

    rec = torch.randn(d, d, d // 2 + 1, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, rec)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backprojection_gradient_and_weights(backend):
    """Backprojection grad (exact adjoint = forward projection) and weight output."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    P = 6
    dh = d // 2 + 1
    rot = torch.tensor(
        Rotation.random(P, random_state=1).as_matrix(), dtype=torch.float32
    ).unsqueeze(0)
    cut = 0.25
    w_func = torch.randn(d, d, dh, dtype=torch.complex64)

    def loss(p):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            p, (d,) * 3, zyx_matrices=True, rotation_matrices=rot, fftfreq_max=cut
        )
        return torch.real(torch.sum(torch.conj(w_func) * dvol))

    proj = torch.randn(P, d, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, proj)

    # weight accumulation returns a matching real volume
    weights = torch.rand(P, d, dh, dtype=torch.float32)
    data_vol, weight_vol = backend.insert_central_slices_rfft_3d(
        proj.detach(),
        (d,) * 3,
        zyx_matrices=True,
        rotation_matrices=rot,
        weights=weights,
    )
    assert weight_vol is not None
    assert weight_vol.shape == data_vol.shape
    assert weight_vol.dtype == torch.float32
    # no weights -> the weight volume of unit weights
    _, unit_w = backend.insert_central_slices_rfft_3d(
        proj.detach(), (d,) * 3, zyx_matrices=True, rotation_matrices=rot
    )
    _, ones_w = backend.insert_central_slices_rfft_3d(
        proj.detach(),
        (d,) * 3,
        zyx_matrices=True,
        rotation_matrices=rot,
        weights=torch.ones(weights.shape),
    )
    assert torch.allclose(unit_w, ones_w)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_gradients(backend):
    """Tricubic forward and backprojection gradients are exact."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    dh = d // 2 + 1
    P = 5
    rot = torch.tensor(
        Rotation.random(P, random_state=1).as_matrix(), dtype=torch.float32
    ).unsqueeze(0)
    cut = 0.25

    wf = torch.randn(P, d, dh, dtype=torch.complex64)
    wv = torch.randn(d, d, dh, dtype=torch.complex64)

    def forward_loss(rec):
        proj = backend.extract_central_slices_rfft_3d(
            rec,
            zyx_matrices=True,
            rotation_matrices=rot,
            fftfreq_max=cut,
            interpolation="cubic",
        )
        return torch.real(torch.sum(torch.conj(wf) * proj))

    def backproject_loss(proj):
        vol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            fftfreq_max=cut,
            interpolation="cubic",
        )
        return torch.real(torch.sum(torch.conj(wv) * vol))

    rec = torch.randn(d, d, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(forward_loss, rec)
    proj = torch.randn(P, d, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(backproject_loss, proj)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_forward_pose_gradients(backend, interp):
    """Forward-projection gradients w.r.t. rotations and shifts (finite difference)."""
    torch.manual_seed(0)
    d, P = 20, 3
    cut = 0.25  # interior samples (avoids the boundary clamp/drop asymmetry)
    vol = torch.randn(d, d, d // 2 + 1, dtype=torch.complex64)
    rot0 = random_rotations(P, 1).unsqueeze(0)
    sh0 = torch.randn(1, P, 2) * 0.5
    target = torch.randn(P, d, d // 2 + 1, dtype=torch.complex64)

    def proj_loss(rot, sh):
        p = backend.extract_central_slices_rfft_3d(
            vol,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation=interp,
            yx_shifts=True,
        )
        return ((p - target).abs() ** 2).sum()

    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: proj_loss(r, None), rot, eps=3e-4) < 5e-2

    shift = sh0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: proj_loss(rot0, s), shift, eps=1e-3) < 3e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_backprojection_pose_and_weight_gradients(backend, interp):
    """Backprojection gradients w.r.t. rotations, shifts and weights (finite diff)."""
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    proj = _herm_projection(P, d, 7)  # Hermitian: a valid projection stack
    rot0 = random_rotations(P, 1).unsqueeze(0)
    sh0 = torch.randn(1, P, 2) * 0.5
    wts0 = torch.rand(P, d, dh)
    data_t = torch.randn(d, d, dh, dtype=torch.complex64)
    weight_t = torch.randn(d, d, dh)

    def data_loss(rot, sh):
        dvol, _ = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation=interp,
            yx_shifts=True,
        )
        return ((dvol - data_t).abs() ** 2).sum()

    def weight_loss(wts):
        _, wvol = backend.insert_central_slices_rfft_3d(
            proj,
            (d,) * 3,
            zyx_matrices=True,
            rotation_matrices=rot0,
            weights=wts,
            fftfreq_max=cut,
            interpolation=interp,
        )
        return ((wvol - weight_t) ** 2).sum()

    rot = rot0.clone().requires_grad_(True)
    assert _fd_ratio(lambda r: data_loss(r, None), rot, eps=3e-4) < 5e-2

    shift = sh0.clone().requires_grad_(True)
    assert _fd_ratio(lambda s: data_loss(rot0, s), shift, eps=1e-3) < 3e-2

    wts = wts0.clone().requires_grad_(True)
    assert _fd_ratio(weight_loss, wts, eps=1e-3) < 2e-2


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
@pytest.mark.parametrize("name", ["rotation_matrices", "shifts_2d", "shifts_3d"])
def test_extraction_pose_gradients_match_finite_differences(backend, name):
    _assert_matches_finite_differences(
        backend.extract_central_slices_rfft_3d,
        extraction_inputs(),
        name,
        {"interpolation": "cubic"},
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("name", "output_index"),
    [
        ("rotation_matrices", 0),
        ("rotation_matrices", 1),
        ("shifts_2d", 0),
        ("shifts_3d", 0),
    ],
)
def test_insertion_pose_gradients_match_finite_differences(backend, name, output_index):
    _assert_matches_finite_differences(
        backend.insert_central_slices_rfft_3d,
        insertion_inputs(),
        name,
        {"volume_shape": VOLUME_SHAPE, "interpolation": "cubic"},
        output_index,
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
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_line_extract_gradient(backend, interp):
    """Autograd grad of line extraction (adjoint line scatter) is exact."""
    torch.manual_seed(0)
    d, P = 24, 8
    dh = d // 2 + 1
    u = random_directions_3d(P, 1)
    cut = 0.25
    w = torch.randn(P, dh, dtype=torch.complex64)

    def loss(rec):
        ln = backend.extract_central_lines_rfft_3d(
            rec,
            directions=u,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_directions=True,
        )
        return torch.real(torch.sum(torch.conj(w) * ln))

    rec = torch.randn(d, d, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, rec)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_line_insert_gradient_and_weights(backend, interp):
    """Line insertion grad (exact adjoint = line extraction) and weight output."""
    torch.manual_seed(0)
    d, P = 24, 8
    dh = d // 2 + 1
    u = random_directions_3d(P, 1)
    cut = 0.25
    wv = torch.randn(d, d, dh, dtype=torch.complex64)

    def loss(lines):
        vol, _ = backend.insert_central_lines_rfft_3d(
            lines,
            (d,) * 3,
            directions=u,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_directions=True,
        )
        return torch.real(torch.sum(torch.conj(wv) * vol))

    lines = torch.randn(P, dh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, lines)

    weights = torch.rand(P, dh)
    data_vol, weight_vol = backend.insert_central_lines_rfft_3d(
        lines.detach(), (d,) * 3, directions=u, weights=weights, zyx_directions=True
    )
    assert weight_vol is not None
    assert weight_vol.shape == data_vol.shape and weight_vol.dtype == torch.float32
    # no weights -> the weight volume of unit weights
    _, unit_w = backend.insert_central_lines_rfft_3d(
        lines.detach(), (d,) * 3, directions=u, zyx_directions=True
    )
    _, ones_w = backend.insert_central_lines_rfft_3d(
        lines.detach(),
        (d,) * 3,
        directions=u,
        weights=torch.ones(weights.shape),
        zyx_directions=True,
    )
    assert torch.allclose(unit_w, ones_w)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_line_extract_pose_gradients(backend, interp):
    """Forward-line gradients w.r.t. directions and 3D shifts (finite difference)."""
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    vol = torch.randn(d, d, dh, dtype=torch.complex64)
    u0 = random_directions_3d(P, 1)
    s0 = torch.randn(P, 3) * 0.5
    target = torch.randn(P, dh, dtype=torch.complex64)

    def loss(u, s):
        p = backend.extract_central_lines_rfft_3d(
            vol,
            directions=u,
            shifts_3d=s,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_directions=True,
            zyx_shifts=True,
        )
        return ((p - target).abs() ** 2).sum()

    u = u0.clone().requires_grad_(True)
    assert _fd_ratio(lambda x: loss(x, None), u, eps=3e-4) < 5e-2

    s = s0.clone().requires_grad_(True)
    assert _fd_ratio(lambda x: loss(u0, x), s, eps=3e-3) < 3e-2

    # direction grad with a 3D shift active exercises the coupling term
    u = u0.clone().requires_grad_(True)
    assert _fd_ratio(lambda x: loss(x, s0), u, eps=3e-4) < 5e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_line_insert_pose_and_weight_gradients(backend, interp):
    """Line-insertion gradients w.r.t. directions, shifts and weights (finite diff)."""
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    cut = 0.25
    lines = hermitian_lines(P, d, 7)  # Hermitian: a valid line stack
    u0 = random_directions_3d(P, 1)
    s0 = torch.randn(P, 3) * 0.5
    data_t = torch.randn(d, d, dh, dtype=torch.complex64)
    weight_cotangent = torch.randn(d, d, dh)

    def data_loss(u, s):
        dvol, _ = backend.insert_central_lines_rfft_3d(
            lines,
            (d,) * 3,
            directions=u,
            shifts_3d=s,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_directions=True,
            zyx_shifts=True,
        )
        return ((dvol - data_t).abs() ** 2).sum()

    u = u0.clone().requires_grad_(True)
    assert _fd_ratio(lambda x: data_loss(x, None), u, eps=3e-4) < 5e-2

    s = s0.clone().requires_grad_(True)
    assert _fd_ratio(lambda x: data_loss(u0, x), s, eps=3e-3) < 3e-2

    # weights: the weight volume is linear in the weights, so its gradient is an
    # exact adjoint -- test that directly with an R-linear loss (a dot-product
    # test, robust to the float32 cancellation a quadratic FD would suffer).
    def weight_loss(wts):
        _, wvol = backend.insert_central_lines_rfft_3d(
            lines,
            (d,) * 3,
            directions=u0,
            weights=wts,
            fftfreq_max=cut,
            interpolation=interp,
            zyx_directions=True,
        )
        return (wvol * weight_cotangent).sum()

    wts = torch.rand(P, dh, requires_grad=True)
    assert _linear_grad_ratio_ok(weight_loss, wts)


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_insert_weight_volume_direction_gradient(backend):
    """The weight volume's direction gradient (cubic finite difference).

    The weights are splatted at the sample positions, so a loss on the weight
    volume alone still depends on the directions.
    """
    torch.manual_seed(0)
    d, P = 20, 3
    dh = d // 2 + 1
    lines = hermitian_lines(P, d, 7)
    wts = torch.rand(P, dh)
    weight_cotangent = torch.randn(d, d, dh)

    def weight_loss(u):
        _, wvol = backend.insert_central_lines_rfft_3d(
            lines,
            (d,) * 3,
            directions=u,
            weights=wts,
            interpolation="cubic",
            zyx_directions=True,
        )
        return (wvol * weight_cotangent).sum()

    u = random_directions_3d(P, 1).requires_grad_(True)
    assert _fd_ratio(weight_loss, u, eps=1e-3) < 2e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_2d_line_extract_gradient(backend, interp):
    torch.manual_seed(0)
    H, P = 64, 6
    Hh = H // 2 + 1
    u = random_directions(P, 2, 1)
    cut = 0.25
    w = torch.randn(P, Hh, dtype=torch.complex64)

    def loss(img):
        ln = backend.extract_central_lines_rfft_2d(
            img, u, fftfreq_max=cut, interpolation=interp, yx_directions=True
        )
        return torch.real(torch.sum(torch.conj(w) * ln))

    img = torch.randn(H, Hh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, img)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_2d_line_insert_gradient_and_weights(backend, interp):
    torch.manual_seed(0)
    H, P = 64, 6
    Hh = H // 2 + 1
    u = random_directions(P, 2, 1)
    cut = 0.25
    wv = torch.randn(H, Hh, dtype=torch.complex64)

    def loss(lines):
        img, _ = backend.insert_central_lines_rfft_2d(
            lines,
            (H,) * 2,
            u,
            fftfreq_max=cut,
            interpolation=interp,
            yx_directions=True,
        )
        return torch.real(torch.sum(torch.conj(wv) * img))

    lines = torch.randn(P, Hh, dtype=torch.complex64, requires_grad=True)
    assert _linear_grad_ratio_ok(loss, lines)

    weights = torch.rand(P, Hh)
    img, wimg = backend.insert_central_lines_rfft_2d(
        lines.detach(), (H,) * 2, u, weights=weights, yx_directions=True
    )
    assert wimg is not None and wimg.shape == img.shape and wimg.dtype == torch.float32
    # no weights -> the weight image of unit weights
    _, unit_w = backend.insert_central_lines_rfft_2d(
        lines.detach(), (H,) * 2, u, yx_directions=True
    )
    _, ones_w = backend.insert_central_lines_rfft_2d(
        lines.detach(),
        (H,) * 2,
        u,
        weights=torch.ones(weights.shape),
        yx_directions=True,
    )
    assert torch.allclose(unit_w, ones_w)


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_extract_direction_gradient(backend):
    """Forward 2D-line direction gradient (cubic FD; bicubic is C1 so FD is clean)."""
    torch.manual_seed(0)
    H, P = 40, 3
    Hh = H // 2 + 1
    cut = 0.25
    img = torch.randn(H, Hh, dtype=torch.complex64)
    u0 = random_directions(P, 2, 1)
    target = torch.randn(P, Hh, dtype=torch.complex64)

    def loss(u):
        ln = backend.extract_central_lines_rfft_2d(
            img, u, fftfreq_max=cut, interpolation="cubic", yx_directions=True
        )
        return ((ln - target).abs() ** 2).sum()

    u = u0.clone().requires_grad_(True)
    assert _fd_ratio(loss, u, eps=3e-4) < 5e-2


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_insert_direction_and_weight_gradients(backend):
    """Insertion direction gradient (cubic FD) and weight gradient (dot-product)."""
    torch.manual_seed(0)
    H, P = 40, 3
    Hh = H // 2 + 1
    cut = 0.25
    lines = hermitian_lines(P, H, 7)
    u0 = random_directions(P, 2, 1)
    data_t = torch.randn(H, Hh, dtype=torch.complex64)

    def data_loss(u):
        img, _ = backend.insert_central_lines_rfft_2d(
            lines,
            (H,) * 2,
            u,
            fftfreq_max=cut,
            interpolation="cubic",
            yx_directions=True,
        )
        return ((img - data_t).abs() ** 2).sum()

    u = u0.clone().requires_grad_(True)
    assert _fd_ratio(data_loss, u, eps=3e-4) < 5e-2

    # weight image is linear in the weights -> exact adjoint (dot-product test)
    wc = torch.randn(H, Hh)

    def weight_loss(wts):
        _, wimg = backend.insert_central_lines_rfft_2d(
            lines, (H,) * 2, u0, weights=wts, fftfreq_max=cut, yx_directions=True
        )
        return (wimg * wc).sum()

    wts = torch.rand(P, Hh, requires_grad=True)
    assert _linear_grad_ratio_ok(weight_loss, wts)


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_insert_weight_image_direction_gradient(backend):
    """The weight image's direction gradient (cubic finite difference).

    The weights are splatted at the sample positions, so a loss on the weight
    image alone still depends on the directions.
    """
    torch.manual_seed(0)
    H, P = 40, 3
    Hh = H // 2 + 1
    lines = hermitian_lines(P, H, 7)
    wts = torch.rand(P, Hh)
    weight_cotangent = torch.randn(H, Hh)

    def weight_loss(u):
        _, wimg = backend.insert_central_lines_rfft_2d(
            lines, (H,) * 2, u, weights=wts, interpolation="cubic", yx_directions=True
        )
        return (wimg * weight_cotangent).sum()

    u = random_directions(P, 2, 1).requires_grad_(True)
    assert _fd_ratio(weight_loss, u, eps=1e-3) < 2e-2


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_line_shift_gradients(backend):
    """Extract and insert gradients w.r.t. the 2D shift (cubic FD)."""
    torch.manual_seed(0)
    H, P = 48, 3
    Hh = H // 2 + 1
    cut = 0.25
    img = torch.randn(H, Hh, dtype=torch.complex64)
    u = random_directions(P, 2, 1)
    t0 = torch.randn(P, 2) * 0.5
    target = torch.randn(P, Hh, dtype=torch.complex64)

    def eloss(sh):
        ln = backend.extract_central_lines_rfft_2d(
            img,
            u,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation="cubic",
            yx_directions=True,
            yx_shifts=True,
        )
        return ((ln - target).abs() ** 2).sum()

    sh = t0.clone().requires_grad_(True)
    assert _fd_ratio(eloss, sh, eps=1e-3) < 3e-2

    lines = hermitian_lines(P, H, 7)
    data_t = torch.randn(H, Hh, dtype=torch.complex64)

    def iloss(sh):
        img2, _ = backend.insert_central_lines_rfft_2d(
            lines,
            (H,) * 2,
            u,
            shifts_2d=sh,
            fftfreq_max=cut,
            interpolation="cubic",
            yx_directions=True,
            yx_shifts=True,
        )
        return ((img2 - data_t).abs() ** 2).sum()

    sh = t0.clone().requires_grad_(True)
    assert _fd_ratio(iloss, sh, eps=1e-3) < 3e-2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["directions", "shifts"])
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_line_extraction_pose_gradients_match_finite_differences(backend, kind, name):
    if name == "shifts":
        name = LINE_KINDS[kind]["shifts"]
    _assert_matches_finite_differences(
        line_function(backend, "extract", kind),
        line_extraction_inputs(kind),
        name,
        {"interpolation": "cubic"},
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("name", "output_index"), [("directions", 0), ("directions", 1), ("shifts", 0)]
)
@pytest.mark.parametrize("kind", LINE_KINDS)
def test_line_insertion_pose_gradients_match_finite_differences(
    backend, kind, name, output_index
):
    if name == "shifts":
        name = LINE_KINDS[kind]["shifts"]
    _assert_matches_finite_differences(
        line_function(backend, "insert", kind),
        line_insertion_inputs(kind),
        name,
        {**array_shape_kwargs(kind), "interpolation": "cubic"},
        output_index,
    )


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
