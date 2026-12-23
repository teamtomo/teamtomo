import pytest
import torch

from torch_cryo_image_models import (
    apply_gain,
    correct_defects,
    find_hot_pixels,
    find_reference_orientation,
    orient_reference,
    orientation_from_motioncor,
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
def test_orientation_from_motioncor(rotation, flip, expected):
    orientation = orientation_from_motioncor(rotation=rotation, flip=flip)
    oriented = orient_reference(REFERENCE, orientation)
    torch.testing.assert_close(oriented, torch.tensor(expected, dtype=torch.float32))


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        ([[1, 0], [0, 1]], [[1, 2, 3], [4, 5, 6]]),
        ([[-1, 0], [0, 1]], [[4, 5, 6], [1, 2, 3]]),
        ([[1, 0], [0, -1]], [[3, 2, 1], [6, 5, 4]]),
        ([[0, 1], [1, 0]], [[1, 4], [2, 5], [3, 6]]),
        # oriented[y, x] = reference[-x, y], from the centres
        ([[0, -1], [1, 0]], [[4, 1], [5, 2], [6, 3]]),
    ],
)
def test_orient_reference_reads_the_reference_at_m_times_i(orientation, expected):
    oriented = orient_reference(REFERENCE, torch.tensor(orientation))
    torch.testing.assert_close(oriented, torch.tensor(expected, dtype=torch.float32))


@pytest.mark.parametrize(("rotation", "flip"), [(4, 0), (-1, 0), (0, 3)])
def test_orientation_from_motioncor_rejects_unknown_codes(rotation, flip):
    with pytest.raises(ValueError, match="must be"):
        orientation_from_motioncor(rotation=rotation, flip=flip)


@pytest.mark.parametrize(
    "orientation", [[[1, 1], [0, 1]], [[2, 0], [0, 1]], [[1, 0, 0], [0, 1, 0]]]
)
def test_orient_reference_rejects_non_permutations(orientation):
    with pytest.raises(ValueError, match="signed permutation"):
        orient_reference(REFERENCE, torch.tensor(orientation))


@pytest.mark.parametrize("multiply", [True, False])
def test_find_reference_orientation_recovers_the_gain_orientation(multiply):
    """Frames carrying a gain's pattern, on a specimen gradient, rank the
    orientation that put the gain onto them first, and only the 4 orientations
    that fit a non-square frame."""
    generator = torch.Generator().manual_seed(0)
    gain = 1 + 0.05 * torch.randn(48, 64, generator=generator)
    truth = orientation_from_motioncor(rotation=1, flip=1)
    oriented = orient_reference(gain, truth)
    pattern = 1 / oriented if multiply else oriented
    specimen = torch.linspace(20, 40, 48).expand(64, 48)
    frames = torch.poisson((specimen * pattern).expand(10, 64, 48), generator=generator)
    orientations, correlations = find_reference_orientation(
        frames, gain, multiply=multiply
    )
    assert orientations.shape == (4, 2, 2)
    assert torch.equal(orientations[0], truth)
    assert correlations[0] > 0.5
    assert correlations[1:].abs().max() < 0.1


def test_find_reference_orientation_rejects_a_gain_of_another_shape():
    with pytest.raises(ValueError, match="no orientation"):
        find_reference_orientation(torch.ones(2, 8, 8), torch.ones(6, 8))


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


@pytest.mark.parametrize(
    "correct",
    [
        lambda frames: apply_gain(frames, REFERENCE),
        lambda frames: subtract_dark(frames, REFERENCE),
        lambda frames: correct_defects(frames, torch.zeros(2, 3, dtype=torch.bool)),
        find_hot_pixels,
    ],
    ids=["apply_gain", "subtract_dark", "correct_defects", "find_hot_pixels"],
)
def test_integer_frames_are_rejected(correct):
    """Integer frames would truncate a gain of 1.37 to 1, or wrap a uint8 dark
    subtraction around to 254."""
    with pytest.raises(TypeError, match="floating point"):
        correct(torch.full((4, 2, 3), 10, dtype=torch.int16))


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


def test_hot_pixels_are_found_on_the_sum_and_removed():
    """Persistent hot pixels are found however sparse the frames, while a pixel
    where electrons landed in a single frame is left alone."""
    generator = torch.Generator().manual_seed(0)
    rate = torch.full((64, 64), 0.08)
    rate[:, 32:] = 0.4  # a specimen edge, which the local median cancels
    frames = torch.poisson(rate.expand(200, 64, 64), generator=generator)
    hot = frames.clone()
    hot[:, 30, 40] += 2.0
    hot[:, 1, 1] += 2.0  # outside the central half the noise comes from
    hot[17, 10, 20] += 3.0  # electrons in one frame, not a hot pixel
    expected = torch.zeros(64, 64, dtype=torch.bool)
    expected[30, 40] = expected[1, 1] = True
    assert torch.equal(find_hot_pixels(hot), expected)

    removed = remove_hot_pixels(hot)
    assert torch.equal(removed[:, ~expected], hot[:, ~expected])
    neighbours = frames[:, 29:32, 39:42].sum(dim=(-2, -1)) - frames[:, 30, 40]
    torch.testing.assert_close(removed[:, 30, 40], neighbours / 8)


def test_find_hot_pixels_on_flat_frames_finds_none():
    assert not find_hot_pixels(torch.ones(3, 16, 16)).any()
