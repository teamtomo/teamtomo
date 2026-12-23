"""Inputs and cases of the central slices and lines, shared by test modules.

Small seeded arrays (side ``SIDELENGTH``) and poses, the keyword arguments of the
cases every backend is compared on, and the gradient of a fixed random linear
loss of an operator's output.
"""

import math

import torch
from scipy.spatial.transform import Rotation

SIDELENGTH = 16


VOLUME_SHAPE = (SIDELENGTH,) * 3


# an anisotropic magnification with shear, so it mixes y and x
MAGNIFICATION = torch.tensor([[1.04, 0.03], [-0.02, 0.97]])


N_POSES = 5


N_CHANNELS = 2


def random_rotations(n, seed, batch=()):
    matrices = Rotation.random(n * math.prod(batch), random_state=seed).as_matrix()
    return torch.tensor(matrices, dtype=torch.float32).reshape(*batch, n, 3, 3)


def random_volume_rfft(*batch, seed=0):
    generator = torch.Generator().manual_seed(seed)
    volume = torch.randn(*batch, *(SIDELENGTH,) * 3, generator=generator)
    return torch.fft.rfftn(volume, dim=(-3, -2, -1))


def random_image_rfft(*batch, seed=1):
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(*batch, SIDELENGTH, SIDELENGTH, generator=generator)
    return torch.fft.rfftn(images, dim=(-2, -1))


def random_shifts(*shape, seed=2):
    generator = torch.Generator().manual_seed(seed)
    return 2.0 * torch.randn(*shape, generator=generator)


def linear_loss(output, seed=3):
    """A fixed random linear functional of a (complex) output, to backpropagate.

    Summed over the outputs of a function with several.
    """
    if isinstance(output, tuple):
        return sum(linear_loss(o, seed + i) for i, o in enumerate(output))
    generator = torch.Generator().manual_seed(seed)
    output = torch.view_as_real(output) if output.is_complex() else output
    return (output * torch.randn(output.shape, generator=generator)).sum()


EXTRACTION_CASES = {
    "plain": {},
    "shifts": {
        "shifts_2d": random_shifts(N_POSES, 2),
        "shifts_3d": random_shifts(N_POSES, 3),
    },
    "output_shape": {"output_shape": (24, 24)},
    "oversampled": {"output_shape": (10, 10)},
    "fftfreq_max": {"fftfreq_max": 0.3},
    "every_frequency": {"fftfreq_max": None},
    "every_frequency_oversampled": {"fftfreq_max": None, "output_shape": (10, 10)},
    "ewald": {"apply_ewald_curvature": True, "ewald_px_size": 0.1},
    "magnification": {"transform_matrix": MAGNIFICATION},
    "magnification_ewald": {
        "transform_matrix": MAGNIFICATION,
        "apply_ewald_curvature": True,
        "ewald_px_size": 0.1,
    },
}


INSERTION_CASES = {
    "plain": {},
    "weights": {"weights": torch.rand(N_POSES, SIDELENGTH, SIDELENGTH // 2 + 1)},
    "shifts": {
        "shifts_2d": random_shifts(N_POSES, 2),
        "shifts_3d": random_shifts(N_POSES, 3),
    },
    "oversampling_2": {"volume_shape": (2 * SIDELENGTH,) * 3},
    "oversampling_1.5": {"volume_shape": (24,) * 3},
    "fftfreq_max": {"fftfreq_max": 0.3},
    "every_frequency": {"fftfreq_max": None},
    "every_frequency_oversampling_2": {
        "fftfreq_max": None,
        "volume_shape": (2 * SIDELENGTH,) * 3,
    },
    "ewald": {"apply_ewald_curvature": True, "ewald_px_size": 0.1},
    "magnification": {"transform_matrix": MAGNIFICATION},
}


def gradients_of(function, inputs, kwargs, output_index=None):
    """Gradients of ``linear_loss`` w.r.t. each tensor in ``inputs`` (name -> tensor).

    For a function with several outputs, ``output_index`` picks the one the loss is
    taken over (all of them by default).
    """
    leaves = {name: t.clone().requires_grad_(True) for name, t in inputs.items()}
    output = function(**leaves, **kwargs)
    if output_index is not None:
        output = output[output_index]
    linear_loss(output).backward()
    return {name: leaf.grad for name, leaf in leaves.items()}


def extraction_inputs():
    return {
        "volume_rfft": random_volume_rfft(),
        "rotation_matrices": random_rotations(N_POSES, seed=4),
        "shifts_2d": random_shifts(N_POSES, 2),
        "shifts_3d": random_shifts(N_POSES, 3),
    }


def insertion_inputs(weighted=True):
    """Differentiable insertion inputs, with ``weights`` unless not ``weighted``."""
    generator = torch.Generator().manual_seed(9)
    inputs = {
        "image_rfft": random_image_rfft(N_POSES),
        "rotation_matrices": random_rotations(N_POSES, seed=4),
        "shifts_2d": random_shifts(N_POSES, 2),
        "shifts_3d": random_shifts(N_POSES, 3),
    }
    if weighted:
        inputs["weights"] = torch.rand(
            N_POSES, SIDELENGTH, SIDELENGTH // 2 + 1, generator=generator
        )
    return inputs


# for the transform_matrix gradient; the identity has one too
MATRIX_GRADIENT_CASES = {
    "identity": torch.eye(2),
    "stretch": torch.tensor([[1.04, 0.0], [0.0, 0.97]]),
    "shear": torch.tensor([[1.0, 0.05], [0.02, 1.01]]),
}


# the single-array functions that take a transform_matrix
MATRIX_TARGETS = [
    "extract_central_slices_rfft_3d",
    "project_3d_to_2d",
    "insert_central_slices_rfft_3d",
    "backproject_2d_to_3d",
]


def matrix_gradient_inputs(target, sidelength):
    """Inputs of ``target`` at ``sidelength``: the differentiable ones but the
    matrix, and the other arguments the call needs."""
    generator = torch.Generator().manual_seed(11)
    poses = {
        "rotation_matrices": random_rotations(N_POSES, seed=4),
        "shifts_2d": random_shifts(N_POSES, 2),
        "shifts_3d": random_shifts(N_POSES, 3),
    }
    if target in ("extract_central_slices_rfft_3d", "project_3d_to_2d"):
        volume = torch.randn((sidelength,) * 3, generator=generator)
        if target == "project_3d_to_2d":
            return {"volume": volume, **poses}, {}
        return {"volume_rfft": torch.fft.rfftn(volume), **poses}, {}
    images = torch.randn(N_POSES, sidelength, sidelength, generator=generator)
    if target == "backproject_2d_to_3d":
        return {"images": images, **poses}, {}
    image_rfft = torch.fft.rfftn(images, dim=(-2, -1))
    weights = torch.rand(image_rfft.shape, generator=generator)
    inputs = {"image_rfft": image_rfft, "weights": weights, **poses}
    return inputs, {"volume_shape": (sidelength,) * 3}


# per line dimension: the array lines are cut from, and the name of the shift
# argument
LINE_KINDS = {
    "3d": {
        "array": lambda *batch: random_volume_rfft(*batch),
        "ndim": 3,
        "shifts": "shifts_3d",
    },
    "2d": {
        "array": lambda *batch: random_image_rfft(*batch),
        "ndim": 2,
        "shifts": "shifts_2d",
    },
}


def array_shape_kwargs(kind, sidelength=SIDELENGTH):
    """The ``volume_shape`` / ``image_shape`` keyword of a line insertion."""
    if kind == "3d":
        return {"volume_shape": (sidelength,) * 3}
    return {"image_shape": (sidelength,) * 2}


def line_function(module, operation, kind, multichannel=False):
    """A central-line function of ``module``."""
    return getattr(module, line_name(operation, kind, multichannel))


def random_directions(n, ndim, seed, batch=()):
    generator = torch.Generator().manual_seed(seed)
    directions = torch.randn(*batch, n, ndim, generator=generator)
    return directions / directions.norm(dim=-1, keepdim=True)


def random_lines_rfft(*batch, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.fft.rfft(torch.randn(*batch, SIDELENGTH, generator=generator))


def random_line_weights(*batch, seed=9):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(*batch, SIDELENGTH // 2 + 1, generator=generator)


def line_case_kwargs(kind, case):
    """Keyword arguments for one of the line cases below."""
    shifts, ndim = LINE_KINDS[kind]["shifts"], LINE_KINDS[kind]["ndim"]
    return {
        "plain": {},
        "shifts": {shifts: random_shifts(N_POSES, ndim)},
        "output_length": {"output_length": 24},
        "oversampled": {"output_length": 10},
        "fftfreq_max": {"fftfreq_max": 0.3},
    }[case]


def line_extraction_inputs(kind):
    ndim = LINE_KINDS[kind]["ndim"]
    array_name = "volume_rfft" if kind == "3d" else "image_rfft"
    return {
        array_name: LINE_KINDS[kind]["array"](),
        "directions": random_directions(N_POSES, ndim, seed=4),
        LINE_KINDS[kind]["shifts"]: random_shifts(N_POSES, ndim),
    }


def line_insertion_inputs(kind, weighted=True):
    ndim = LINE_KINDS[kind]["ndim"]
    inputs = {
        "lines": random_lines_rfft(N_POSES),
        "directions": random_directions(N_POSES, ndim, seed=4),
        LINE_KINDS[kind]["shifts"]: random_shifts(N_POSES, ndim),
    }
    if weighted:
        inputs["weights"] = random_line_weights(N_POSES)
    return inputs


# (array side, projection side): odd throughout, an odd slice or line of an even
# array, and an even one of an odd array
ODD_SIDES = {"odd": (15, 15), "odd_projection": (16, 11), "odd_array": (15, 10)}


def random_rfft(shape, ndim, seed):
    """The rfft over the last ``ndim`` axes of a random real array."""
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(shape, generator=generator)
    return torch.fft.rfftn(real, dim=tuple(range(-ndim, 0)))


def line_name(operation, kind, multichannel=False):
    """The name of a central-line function: ``extract``/``insert``, ``3d``/``2d``."""
    suffix = "_multichannel" if multichannel else ""
    return f"{operation}_central_lines_rfft_{kind}{suffix}"


def gaussian_blob(sidelength: int, sigma: float = 4.0) -> torch.Tensor:
    """Isotropic Gaussian centred in a cubic box."""
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.exp(-(zz**2 + yy**2 + xx**2) / (2 * sigma**2))


def random_directions_3d(n, seed):
    """n random zyx unit directions (the line's ``u = R @ x_hat``)."""
    return random_rotations(n, seed)[
        :, :, 2
    ].contiguous()  # third column of the zyx matrix


def rfft_layouts(volume: torch.Tensor):
    """Return (rfft, rfft_shifted) for a real cubic volume.

    rfft         : rfft with DC at origin (unshifted)  -- this package's layout
    rfft_shifted : fftshifted on z/y (DC centered)     -- the classic layout
    """
    v = torch.fft.fftshift(volume, dim=(-3, -2, -1))
    full = torch.fft.rfftn(v, dim=(-3, -2, -1))
    rfft_shifted = torch.fft.fftshift(full, dim=(-3, -2))
    rfft = torch.fft.ifftshift(rfft_shifted, dim=(-3, -2)).contiguous()
    return rfft, rfft_shifted
