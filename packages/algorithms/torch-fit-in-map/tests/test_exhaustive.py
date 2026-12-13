"""Tests for the exhaustive SO(3) search."""

import pytest
import torch
from torch_so3 import get_symmetry_ranges, get_uniform_euler_angles

from torch_fit_in_map import (
    ExhaustiveSearchConfig,
    GradientRefinementConfig,
    exhaustive_search,
    fit_map_in_map,
)
from torch_fit_in_map._exhaustive import (
    _argmax_to_shift,
    _euler_zyz_to_4x4_zyx,
    _exhaustive_topk,
    _parse_symmetry,
)


def test_align_identity_no_transform():
    """Self-alignment should recover near-identity rotation and zero shift."""
    ref = torch.rand(24, 24, 24)
    result = exhaustive_search(
        ref,
        ref,
        config=ExhaustiveSearchConfig(angular_step_degrees=15.0),
        verbose=False,
    )
    assert result.rotation_matrix.shape == (3, 3)
    assert result.translation_pixels.shape == (3,)
    # Self-alignment: rotation should be close to identity
    assert torch.allclose(result.rotation_matrix, torch.eye(3), atol=0.1)
    # Translation should be within one voxel
    assert result.translation_pixels.abs().max().item() < 2.0


def test_euler_zyz_identity():
    """ZYZ (0, 0, 0) should give identity matrix."""
    angles = torch.tensor([[0.0, 0.0, 0.0]])
    M = _euler_zyz_to_4x4_zyx(angles)
    assert M.shape == (1, 4, 4)
    expected = torch.eye(4).unsqueeze(0)
    assert torch.allclose(M, expected, atol=1e-5)


def test_argmax_to_shift_positive():
    """Index below half-size should give a positive shift."""
    shape = (16, 16, 16)
    t = _argmax_to_shift(torch.tensor(2 * 16 * 16 + 3 * 16 + 4), shape)
    assert t[0] == pytest.approx(2.0)
    assert t[1] == pytest.approx(3.0)
    assert t[2] == pytest.approx(4.0)


def test_argmax_to_shift_wrapped():
    """Index above half-size should give a negative (wrapped) shift."""
    shape = (16, 16, 16)
    # Index 14 in a size-16 dim -> 14 - 16 = -2
    flat = 14 * 16 * 16
    t = _argmax_to_shift(torch.tensor(flat), shape)
    assert t[0] == pytest.approx(-2.0)


def test_argmax_to_shift_batched():
    """A batch of indices should give one shift per index."""
    flat = torch.tensor([2 * 12 * 10 + 3 * 10 + 4, 15 * 12 * 10 + 7 * 10 + 5])
    expected = torch.tensor([[2.0, 3.0, 4.0], [-1.0, -5.0, 5.0]])
    assert torch.equal(_argmax_to_shift(flat, (16, 12, 10)), expected)


def test_config_pixel_size_angstroms():
    """pixel_size_angstroms should populate translation_angstroms."""
    ref = torch.rand(20, 20, 20)
    cfg = ExhaustiveSearchConfig(angular_step_degrees=20.0, pixel_size_angstroms=1.5)
    result = exhaustive_search(ref, ref, config=cfg)
    assert result.translation_angstroms is not None
    assert result.translation_angstroms.shape == (3,)


def test_parse_symmetry_cyclic():
    assert _parse_symmetry("C1") == ("C", 1)
    assert _parse_symmetry("C4") == ("C", 4)
    assert _parse_symmetry("c6") == ("C", 6)


def test_parse_symmetry_dihedral():
    assert _parse_symmetry("D2") == ("D", 2)


def test_parse_symmetry_special():
    assert _parse_symmetry("T") == ("T", 1)
    assert _parse_symmetry("O") == ("O", 1)
    assert _parse_symmetry("I") == ("I", 1)


def test_parse_symmetry_invalid():
    with pytest.raises(ValueError):
        _parse_symmetry("X3")
    with pytest.raises(ValueError):
        _parse_symmetry("C0")


def test_symmetry_reduces_search_space():
    """C4 symmetry should sample fewer orientations than C1."""
    step = 15.0
    r_c1 = get_symmetry_ranges("C", 1)
    r_c4 = get_symmetry_ranges("C", 4)
    n_c1 = get_uniform_euler_angles(
        psi_step=step, theta_step=step, **r_c1._asdict()
    ).shape[0]
    n_c4 = get_uniform_euler_angles(
        psi_step=step, theta_step=step, **r_c4._asdict()
    ).shape[0]
    assert n_c4 < n_c1


def test_exhaustive_search_with_symmetry():
    """C1 search should recover near-identity rotation for self-alignment."""
    ref = torch.rand(20, 20, 20)
    cfg = ExhaustiveSearchConfig(angular_step_degrees=20.0, symmetry="C1")
    result = exhaustive_search(ref, ref, config=cfg, verbose=False)
    assert torch.allclose(result.rotation_matrix, torch.eye(3), atol=0.15)


def test_exhaustive_topk_returns_k_results():
    """_exhaustive_topk with n_start=3 should return 3 results sorted best-first."""
    ref = torch.rand(20, 20, 20)
    cfg = ExhaustiveSearchConfig(angular_step_degrees=30.0, n_start=3)
    results = _exhaustive_topk(ref, ref, config=cfg, mask=None, verbose=False)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_exhaustive_topk_independent_of_batching():
    """Batch size and device split should not change the returned poses."""
    torch.manual_seed(0)
    ref, mobile = torch.rand(2, 16, 16, 16)

    def search(**kwargs):
        cfg = ExhaustiveSearchConfig(angular_step_degrees=60.0, n_start=4, **kwargs)
        return _exhaustive_topk(ref, mobile, config=cfg, mask=None, verbose=False)

    expected = search(rotation_batch_size=1)
    for results in (
        search(rotation_batch_size=7),
        search(rotation_batch_size=7, devices=["cpu", "cpu"]),
    ):
        assert len(results) == 4
        for result, exp in zip(results, expected, strict=True):
            assert result.score == pytest.approx(exp.score, rel=1e-5)
            assert torch.equal(result.rotation_matrix, exp.rotation_matrix)
            assert torch.equal(result.translation_pixels, exp.translation_pixels)


def test_exhaustive_topk_more_starts_than_rotations():
    """n_start above the number of rotations should return every rotation."""
    ref = torch.rand(12, 12, 12)
    cfg = ExhaustiveSearchConfig(angular_step_degrees=90.0, n_start=10_000)
    results = _exhaustive_topk(ref, ref, config=cfg, mask=None, verbose=False)
    n_rotations = get_uniform_euler_angles(psi_step=90.0, theta_step=90.0).shape[0]
    assert len(results) == n_rotations


def test_fit_map_in_map_multistart():
    """Multiple starts should return the best NCC-scored refined result."""
    ref = torch.rand(20, 20, 20)
    cfg = ExhaustiveSearchConfig(angular_step_degrees=30.0, n_start=3)
    result = fit_map_in_map(
        ref,
        ref,
        exhaustive_config=cfg,
        gradient_config=GradientRefinementConfig(n_iterations=5),
        verbose=False,
    )
    # The refined score is NCC in [-1, 1]; self-alignment should be positive.
    assert result.score > 0.0


def _c4_symmetric_blobs(rotation: torch.Tensor, n: int = 24) -> torch.Tensor:
    """Asymmetric blobs made C4-symmetric about z, then rotated: V(R^T x)."""
    generator = torch.Generator().manual_seed(1)
    centres = torch.randn(5, 3, generator=generator) * 4  # zyx
    weights = torch.rand(5, generator=generator) + 0.5
    z, y, x = centres.unbind(-1)
    copies = [centres]
    for _ in range(3):  # +90 deg about z: (x, y) -> (-y, x)
        z, y, x = z, x, -y
        copies.append(torch.stack([z, y, x], -1))
    centres = torch.cat(copies) @ rotation.T
    weights = weights.repeat(4)
    axis = torch.arange(n) - (n - 1) / 2
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    d2 = ((grid[..., None, :] - centres) ** 2).sum(-1)
    return (weights * torch.exp(-d2 / 8)).sum(-1)


@pytest.mark.parametrize("seed", [2, 5])
def test_symmetry_is_symmetry_of_the_reference(seed):
    """A C4 search finds the pose of a mobile map onto a C4-symmetric reference.

    Regression test: the asymmetric unit was taken on the wrong side of the
    rotation, which is only correct for a symmetric *mobile* map.
    """
    rotation = torch.linalg.qr(
        torch.randn(3, 3, generator=torch.Generator().manual_seed(seed))
    ).Q
    rotation = rotation * torch.linalg.det(rotation)
    reference = _c4_symmetric_blobs(torch.eye(3))
    mobile = _c4_symmetric_blobs(rotation)

    def score(symmetry: str) -> float:
        config = ExhaustiveSearchConfig(angular_step_degrees=10.0, symmetry=symmetry)
        return exhaustive_search(reference, mobile, config, verbose=False).score

    assert score("C4") > 0.98 * score("C1")
