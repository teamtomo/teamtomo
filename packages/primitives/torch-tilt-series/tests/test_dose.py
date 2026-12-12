import pytest
import torch

from torch_tilt_series import exposure_order_and_dose

ANGLES = torch.tensor([-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0])


@pytest.mark.parametrize(
    "kwargs, acquired",
    [
        ({"scheme": "continuous"}, [-9, -6, -3, 0, 3, 6, 9]),
        ({"scheme": "bidirectional"}, [0, 3, 6, 9, -3, -6, -9]),
        (
            {"scheme": "bidirectional", "starting_angle": -3.0},
            [-3, 0, 3, 6, 9, -6, -9],
        ),
        ({"scheme": "dose_symmetric"}, [0, 3, -3, 6, -6, 9, -9]),
        ({"scheme": "dose_symmetric", "group_size": 2}, [0, 3, 6, -3, -6, 9, -9]),
        ({"scheme": "dose_symmetric", "group_size": 3}, [0, 3, 6, 9, -3, -6, -9]),
        # one side runs out first
        (
            {"scheme": "dose_symmetric", "starting_angle": 6.0},
            [6, 9, 3, 0, -3, -6, -9],
        ),
        (
            {"scheme": "dose_symmetric", "starting_angle": -3.0, "group_size": 2},
            [-3, 0, 3, -6, -9, 6, 9],
        ),
    ],
)
def test_tilts_sorted_by_exposure_order(kwargs, acquired):
    order, dose = exposure_order_and_dose(ANGLES, dose_per_tilt=3.0, **kwargs)
    assert ANGLES[order.argsort()].tolist() == acquired
    assert dose[order.argsort()].tolist() == [0, 3, 6, 9, 12, 15, 18]


def test_values_are_in_input_order():
    # acquired 0, 3, -3, 6, -6
    order, dose = exposure_order_and_dose(
        torch.tensor([-6.0, -3.0, 0.0, 3.0, 6.0]), dose_per_tilt=2.5
    )
    assert order.tolist() == [4, 2, 0, 1, 3]
    assert dose.tolist() == [10.0, 5.0, 0.0, 2.5, 7.5]

    order, dose = exposure_order_and_dose(
        torch.tensor([3.0, -6.0, 0.0, 6.0, -3.0]), dose_per_tilt=2.5
    )
    assert order.tolist() == [1, 4, 0, 3, 2]
    assert dose.tolist() == [2.5, 10.0, 0.0, 7.5, 5.0]


def test_starts_at_tilt_closest_to_starting_angle():
    angles = torch.tensor([-2.98, 0.02, 3.01])
    order, _ = exposure_order_and_dose(angles, dose_per_tilt=1.0)
    assert order.tolist() == [2, 0, 1]


def test_negated_angles_give_opposite_direction():
    # acquired 3, 0, 6, -3, 9, -6, -9
    order, _ = exposure_order_and_dose(-ANGLES, dose_per_tilt=1.0, starting_angle=-3.0)
    assert ANGLES[order.argsort()].tolist() == [3, 0, 6, -3, 9, -6, -9]


@pytest.mark.parametrize(
    "angles, kwargs, match",
    [
        (ANGLES, {"scheme": "spiral"}, "scheme"),
        (ANGLES, {"group_size": 0}, "group_size"),
        (ANGLES[None], {}, "tilt_angles"),
        (ANGLES[:0], {}, "tilt_angles"),
    ],
)
def test_invalid_input_raises(angles, kwargs, match):
    with pytest.raises(ValueError, match=match):
        exposure_order_and_dose(angles, dose_per_tilt=1.0, **kwargs)
