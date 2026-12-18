"""What 0.7.0 removed or made keyword-only tells old code what to do instead."""

import importlib
import inspect

import pytest
import torch

import torch_fourier_slice as tfs
from torch_fourier_slice import reference

PUBLIC_FUNCTIONS = reference.__all__


@pytest.mark.parametrize(
    "module", ["slice_extraction", "slice_insertion", "experimental"]
)
def test_removed_modules_say_where_the_functions_are(module):
    with pytest.raises(ImportError, match=r"removed in torch-fourier-slice 0\.7\.0"):
        importlib.import_module(f"torch_fourier_slice.{module}")


def test_removed_module_import_of_a_function_says_the_same():
    with pytest.raises(ImportError, match="import its functions from torch_fourier"):
        from torch_fourier_slice.slice_extraction import (  # noqa: F401
            extract_central_slices_rfft_3d,
        )


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        ("extract_central_slices_rfft_2d", "extract_central_lines_rfft_2d"),
        ("transform_slice_2d", "transform_matrix="),
        ("transform_slice_2d_multichannel", "transform_matrix="),
    ],
)
def test_removed_functions_import_and_name_their_replacement(name, replacement):
    """They import (a missing name gives a bare ImportError) and raise on use."""
    removed = getattr(tfs, name)
    assert name not in tfs.__all__

    with pytest.raises(tfs.RemovedInTorchFourierSlice07Error, match=replacement):
        removed(torch.zeros(4, 3), torch.eye(2))


@pytest.mark.parametrize("name", PUBLIC_FUNCTIONS)
def test_only_the_data_and_the_pose_are_positional(name):
    """0.7.0 inserted the shifts ahead of ``fftfreq_max`` / ``pad_factor``, so an
    old positional call would silently bind them to the wrong parameter."""
    parameters = inspect.signature(getattr(tfs, name)).parameters.values()

    positional = [p.name for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD]
    optional_positional = [
        p.name
        for p in parameters
        if p.kind is p.POSITIONAL_OR_KEYWORD and p.default is not p.empty
    ]
    assert optional_positional == []
    assert len(positional) in (2, 3)  # data, [output shape], pose


def test_old_positional_cutoff_raises_instead_of_changing_meaning():
    """`extract(volume, rotations, None)` meant ``fftfreq_max=None`` in 0.6; it
    would now have been taken as ``shifts_3d=None`` with the 0.5 cutoff."""
    volume_rfft = torch.fft.rfftn(torch.zeros(8, 8, 8))
    rotations = torch.eye(3)[None]

    with pytest.raises(TypeError, match="positional argument"):
        tfs.extract_central_slices_rfft_3d(volume_rfft, rotations, None)
    with pytest.raises(TypeError, match="positional argument"):
        tfs.project_3d_to_2d(torch.zeros(8, 8, 8), rotations, 2.0)
    with pytest.raises(TypeError, match="positional argument"):
        reference.backproject_2d_to_3d(torch.zeros(1, 8, 8), rotations, 2.0)
