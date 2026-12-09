"""The multichannel forms and the axis order of every Fourier-layer operation.

A multichannel operation is its single-channel one, channel by channel, with the
channels after the poses (``(bp, bv, ...)``) in what it takes or returns
pose-major. Poses and shifts are xyz by default, and the ``zyx_*`` / ``yx_*``
flags take them in the reverse order.
"""

import pytest
import torch
from _ops import BACKENDS, EXTRACTIONS, INSERTIONS, OPS, op_inputs, run_op

BV = 2  # channels

# the axis-order flag of each pose and shift argument
ORDER_FLAGS = {
    "extract_central_slices_rfft_3d": {
        "shifts_2d": "yx_shifts",
        "shifts_3d": "zyx_shifts",
    },
    "insert_central_slices_rfft_3d": {
        "shifts_2d": "yx_shifts",
        "shifts_3d": "zyx_shifts",
    },
    "extract_central_lines_rfft_3d": {
        "directions": "zyx_directions",
        "shifts_3d": "zyx_shifts",
    },
    "insert_central_lines_rfft_3d": {
        "directions": "zyx_directions",
        "shifts_3d": "zyx_shifts",
    },
    "extract_central_lines_rfft_2d": {
        "directions": "yx_directions",
        "shifts_2d": "yx_shifts",
    },
    "insert_central_lines_rfft_2d": {
        "directions": "yx_directions",
        "shifts_2d": "yx_shifts",
    },
}
POSES = {"rotation_matrices", "directions", "shifts_2d", "shifts_3d"}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", OPS)
def test_poses_and_shifts_default_to_xyz_order(backend, name):
    tensors, static = op_inputs(name)
    flags = ORDER_FLAGS[name]
    flipped = {key: tensors[key].flip(-1) for key in flags}
    xyz = run_op(backend, name, tensors, static)
    reversed_order = run_op(
        backend,
        name,
        {**tensors, **flipped},
        {**static, **dict.fromkeys(flags.values(), True)},
    )
    for a, b in zip(xyz, reversed_order, strict=True):
        # an insertion's atomic adds are not in the same order from run to run
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-5)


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
