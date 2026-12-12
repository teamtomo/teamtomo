"""The multichannel forms and the axis order of every Fourier-layer operation.

A multichannel operation is its single-channel one, channel by channel, with the
channels after the poses (``(bp, bv, ...)``) in what it takes or returns
pose-major. Poses and shifts are ordered like the array axes (zyx / yx), with
no option to reverse them.
"""

import pytest
import torch
from _ops import BACKENDS, EXTRACTIONS, INSERTIONS, OPS, op_inputs, run_op

import torch_fourier_slice

BV = 2  # channels

# the axis-order options removed in 0.7.0
REMOVED_ORDER_FLAGS = (
    "zyx_matrices",
    "zyx_shifts",
    "yx_shifts",
    "zyx_directions",
    "yx_directions",
)
POSES = {"rotation_matrices", "directions", "shifts_2d", "shifts_3d"}


@pytest.mark.parametrize("flag", REMOVED_ORDER_FLAGS)
@pytest.mark.parametrize("name", OPS)
def test_axis_order_options_are_gone(name, flag):
    tensors, static = op_inputs(name)
    with pytest.raises(TypeError, match=flag):
        run_op(torch_fourier_slice, name, tensors, {**static, flag: True})


def _channels(name, shared_poses):
    """``BV`` single-channel calls, and the multichannel call that stacks them."""
    calls = [op_inputs(name, seed=seed)[0] for seed in range(BV)]
    _, static = op_inputs(name)
    insertion = name in INSERTIONS
    stacked = {}
    for key in calls[0]:
        if key in POSES:
            if shared_poses:
                for call in calls[1:]:
                    call[key] = calls[0][key]
                stacked[key] = calls[0][key]
            else:
                stacked[key] = torch.stack([call[key] for call in calls])
        else:  # the data and weights: channels after the poses in an insertion
            dim = 1 if insertion else 0
            stacked[key] = torch.stack([call[key] for call in calls], dim=dim)
    return calls, stacked, static


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("name", "shared_poses"),
    [(name, True) for name in OPS] + [(name, False) for name in EXTRACTIONS],
)
def test_multichannel_is_single_channel_by_channel(backend, name, shared_poses):
    """With poses shared by the channels, and (extractions) one set per channel."""
    calls, stacked, static = _channels(name, shared_poses)
    multichannel = run_op(backend, f"{name}_multichannel", stacked, static)
    for channel, call in enumerate(calls):
        single = run_op(backend, name, call, static)
        for many, one in zip(multichannel, single, strict=True):
            # an insertion returns channel-major volumes, an extraction pose-major
            part = many[channel] if name in INSERTIONS else many[:, channel]
            assert part.shape == one.shape
            assert torch.allclose(part, one, rtol=1e-5, atol=1e-5)
