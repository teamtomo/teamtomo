import pytest
import torch

from torch_exposure import (
    apply_gain,
    correct_defects,
    find_hot_pixels,
    orient_reference,
    remove_hot_pixels,
    subtract_dark,
)

# rows bottom to top (row 0 at the bottom, as IMOD displays them)
REFERENCE = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


@pytest.mark.parametrize(
    ("rotation", "flip", "expected"),
    [
        (0, 0, [[1, 2, 3], [4, 5, 6]]),
        # 90 degrees counter-clockwise with row 0 at the bottom
        (1, 0, [[4, 1], [5, 2], [6, 3]]),
        (2, 0, [[6, 5, 4], [3, 2, 1]]),
        (3, 0, [[3, 6], [2, 5], [1, 4]]),
        (0, 1, [[4, 5, 6], [1, 2, 3]]),
        (0, 2, [[3, 2, 1], [6, 5, 4]]),
        # rotated first, then flipped (MotionCor2, RELION): flipping first gives
        # [[1, 4], [2, 5], [3, 6]]
        (1, 1, [[6, 3], [5, 2], [4, 1]]),
    ],
)
def test_orient_reference(rotation, flip, expected):
    oriented = orient_reference(REFERENCE, rotation=rotation, flip=flip)
    torch.testing.assert_close(oriented, torch.tensor(expected, dtype=torch.float32))


@pytest.mark.parametrize(("rotation", "flip"), [(4, 0), (-1, 0), (0, 3)])
def test_orient_reference_rejects_unknown_codes(rotation, flip):
    with pytest.raises(ValueError, match="must be"):
        orient_reference(REFERENCE, rotation=rotation, flip=flip)


def test_apply_gain_and_subtract_dark():
    frames = torch.full((4, 2, 3), 10.0)
    torch.testing.assert_close(apply_gain(frames, REFERENCE), frames * REFERENCE)
    torch.testing.assert_close(
        apply_gain(frames, REFERENCE, multiply=False), frames / REFERENCE
    )
    torch.testing.assert_close(subtract_dark(frames, REFERENCE), frames - REFERENCE)


def test_references_must_be_oriented():
    frames = torch.zeros(4, 3, 2)
    with pytest.raises(ValueError, match="orient it"):
        apply_gain(frames, REFERENCE)
    with pytest.raises(ValueError, match="orient it"):
        subtract_dark(frames, REFERENCE)


def _ramp(t: int = 2, h: int = 8, w: int = 8) -> torch.Tensor:
    """Frames rising linearly along x, so a pixel is the mean of its neighbours."""
    return torch.arange(w, dtype=torch.float32).expand(t, h, w) + 10.0


def test_correct_defects_fills_a_bad_column_from_its_good_neighbours():
    """A bad column is filled from the columns beside it, not from its own bad
    pixels above and below (which an 8-neighbour mean would include)."""
    frames = _ramp()
    defects = torch.zeros(8, 8, dtype=torch.bool)
    defects[:, 3] = True
    corrupted = frames.clone()
    corrupted[..., 3] = 1000.0
    torch.testing.assert_close(correct_defects(corrupted, defects), frames)


def test_correct_defects_falls_back_to_the_frame_mean_inside_wide_defects():
    frames = torch.full((1, 8, 8), 5.0)
    frames[..., 2:6, 2:6] = 1000.0
    defects = torch.zeros(8, 8, dtype=torch.bool)
    defects[2:6, 2:6] = True
    corrected = correct_defects(frames, defects)
    torch.testing.assert_close(corrected, torch.full((1, 8, 8), 5.0))


def test_correct_defects_noise_and_zero():
    frames = torch.full((50, 16, 16), 3.0)
    defects = torch.zeros(16, 16, dtype=torch.bool)
    defects[4:8, 4:8] = True
    frames[:, defects] = 1000.0
    noise = correct_defects(
        frames, defects, fill="noise", generator=torch.Generator().manual_seed(0)
    )
    assert noise[:, ~defects].eq(3.0).all()
    assert noise[:, defects].mean() == pytest.approx(3.0, abs=0.2)  # Poisson, rate 3
    assert noise[:, defects].std() == pytest.approx(3.0**0.5, abs=0.2)
    zero = correct_defects(frames, defects, fill="zero")
    assert zero[:, defects].eq(0).all()
    assert zero[:, ~defects].eq(3.0).all()


def test_correct_defects_per_frame_mask():
    frames = _ramp(t=3)
    defects = torch.zeros(3, 8, 8, dtype=torch.bool)
    defects[1, 4, 4] = True
    corrupted = frames.clone()
    corrupted[1, 4, 4] = -50.0
    torch.testing.assert_close(correct_defects(corrupted, defects), frames)


def test_correct_defects_rejects_bad_input():
    frames = torch.zeros(2, 8, 8)
    with pytest.raises(ValueError, match="defects shape"):
        correct_defects(frames, torch.zeros(4, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="fill must be"):
        correct_defects(frames, torch.zeros(8, 8, dtype=torch.bool), fill="mean")
    with pytest.raises(TypeError, match="floating point"):
        correct_defects(frames.int(), torch.zeros(8, 8, dtype=torch.bool))


def test_hot_pixels_are_found_and_removed():
    frames = torch.poisson(
        torch.full((4, 64, 64), 20.0), generator=torch.Generator().manual_seed(0)
    )
    hot = frames.clone()
    hot[2, 30, 40] = 5000.0
    hot[0, 1, 1] = 5000.0  # outside the central half the statistics come from
    expected = torch.zeros_like(frames, dtype=torch.bool)
    expected[2, 30, 40] = expected[0, 1, 1] = True
    assert torch.equal(find_hot_pixels(hot), expected)

    removed = remove_hot_pixels(hot)
    assert torch.equal(removed[~expected], frames[~expected])
    neighbours = frames[2, 29:32, 39:42].sum() - frames[2, 30, 40]
    assert removed[2, 30, 40] == pytest.approx(float(neighbours / 8))
