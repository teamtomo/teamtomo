import math

import pytest
import torch

from torch_fourier_filter.dose_weight import dose_weight_movie
from torch_fourier_filter.frame_weights import (
    frame_weights_chunk,
    frame_weights_grid,
    frame_weights_normalization_grid,
    matched_envelope,
)


def _frames(n=8, seed=0, b_scale=300.0):
    g = torch.Generator().manual_seed(seed)
    bfactor = -b_scale * torch.rand(n, generator=g, dtype=torch.float64)
    log_scale = -0.5 * torch.rand(n, generator=g, dtype=torch.float64)
    return bfactor, log_scale


def _amplitudes(bfactor, log_scale, k):
    return torch.exp(bfactor[:, None] * k[None] ** 2 / 4 + log_scale[:, None])


def test_validation():
    with pytest.raises(ValueError):
        frame_weights_grid(torch.zeros(3), torch.zeros(2), (8, 8), 1.0)
    with pytest.raises(ValueError):
        frame_weights_grid(torch.zeros(0), torch.zeros(0), (8, 8), 1.0)
    with pytest.raises(ValueError):
        frame_weights_grid(torch.tensor([0.0, math.nan]), torch.zeros(2), (8, 8), 1.0)


def test_weights_are_normalised_and_match_the_model():
    bfactor, log_scale = _frames()
    shape, px = (16, 16), 1.3
    w = frame_weights_grid(bfactor, log_scale, shape, px)
    assert w.shape == (8, 16, 9)
    assert torch.allclose((w**2).sum(0), torch.ones(16, 9), atol=1e-5)
    k = (
        torch.sqrt(
            torch.fft.fftfreq(16)[:, None] ** 2 + torch.fft.rfftfreq(16)[None, :] ** 2
        ).double()
        / px
    )
    a = torch.exp(bfactor[:, None, None] * k**2 / 4 + log_scale[:, None, None])
    expected = a / torch.sqrt((a**2).sum(0))
    assert torch.allclose(w.double(), expected, atol=1e-5)


def test_common_offset_cancels():
    bfactor, log_scale = _frames()
    assert torch.allclose(
        frame_weights_grid(bfactor, log_scale, (12, 12), 1.0),
        frame_weights_grid(bfactor - 123.0, log_scale + 0.7, (12, 12), 1.0),
        atol=1e-6,
    )


def test_equal_frames_get_equal_weights():
    w = frame_weights_grid(torch.zeros(5), torch.zeros(5), (8, 8), 1.0)
    assert torch.allclose(w, torch.full_like(w, 1 / math.sqrt(5)))


def test_no_underflow_at_high_frequency():
    bfactor = torch.tensor([-3000.0, -3100.0, -3500.0, -4000.0])
    # |k| up to 1.4 / A: exp(-3000 k^2 / 4) underflows float32
    w = frame_weights_grid(bfactor, torch.zeros(4), (32, 32), 0.5)
    assert torch.isfinite(w).all()
    assert torch.allclose((w**2).sum(0), torch.ones_like(w[0]), atol=1e-5)
    # the least damaged frame takes it all
    assert torch.allclose(w[0, 16, 16], torch.tensor(1.0), atol=1e-4)


def test_dose_weight_movie_with_frame_bfactors():
    bfactor, log_scale = _frames(n=7, seed=3)
    shape, px = (20, 20), 1.1
    g = torch.Generator().manual_seed(1)
    movie = torch.fft.rfftn(torch.randn(7, *shape, generator=g), dim=(-2, -1))
    expected = movie * frame_weights_grid(bfactor, log_scale, shape, px)
    full = dose_weight_movie(
        movie, shape, px, frame_bfactors=bfactor, frame_log_scales=log_scale
    )
    chunked = dose_weight_movie(
        movie,
        shape,
        px,
        frame_bfactors=bfactor,
        frame_log_scales=log_scale,
        memory_efficient=True,
        chunk_size=3,
    )
    assert torch.allclose(full, expected, atol=1e-6)
    assert torch.allclose(chunked, expected, atol=1e-6)
    k, log_norm = frame_weights_normalization_grid(
        bfactor, log_scale, shape, px, chunk_size=2
    )
    pieces = [
        frame_weights_chunk(
            movie[s : s + 2], bfactor[s : s + 2], log_scale[s : s + 2], k, log_norm
        )
        for s in range(0, 7, 2)
    ]
    assert torch.allclose(torch.cat(pieces), expected, atol=1e-6)
    with pytest.raises(ValueError):
        dose_weight_movie(
            movie[:5], shape, px, frame_bfactors=bfactor, frame_log_scales=log_scale
        )
    with pytest.raises(ValueError):
        dose_weight_movie(movie, shape, px, frame_bfactors=bfactor)
    with pytest.raises(ValueError):
        frame_weights_chunk(movie[:2], bfactor[:3], log_scale[:3], k, log_norm)


def test_chunk_in_place():
    bfactor, log_scale = _frames(n=3, seed=2)
    shape = (10, 10)
    movie = torch.fft.rfftn(torch.randn(3, *shape), dim=(-2, -1))
    k, log_norm = frame_weights_normalization_grid(bfactor, log_scale, shape, 1.0)
    expected = frame_weights_chunk(movie, bfactor, log_scale, k, log_norm)
    out = frame_weights_chunk(movie, bfactor, log_scale, k, log_norm, in_place=True)
    assert out is movie
    assert torch.allclose(movie, expected)


def test_matched_envelope():
    bfactor, log_scale = _frames(n=10, seed=5)
    k = torch.linspace(0, 0.4, 41, dtype=torch.float64)
    e = matched_envelope(k, bfactor, log_scale)
    a = _amplitudes(bfactor, log_scale, k)
    expected = torch.sqrt((a**2).sum(0)) / torch.sqrt((a[:, :1] ** 2).sum(0))
    assert torch.allclose(e, expected, atol=1e-10)
    assert e[0] == pytest.approx(1.0)
    # A sum weighted unlike the damage has a smaller envelope than the matched one
    # (Cauchy-Schwarz), with the same normalisation at k = 0 when the scales agree
    e_mismatched = matched_envelope(
        k,
        torch.zeros(10, dtype=torch.float64),
        log_scale,
        damage_bfactor=bfactor,
        damage_log_scale=log_scale,
    )
    assert (e_mismatched <= e + 1e-12).all()
    # Any shape, and finite where every frame's amplitude underflows
    k2 = torch.linspace(0, 1.4, 12).reshape(3, 4)
    e2 = matched_envelope(k2, 100 * bfactor.float(), log_scale.float())
    assert e2.shape == (3, 4)
    assert torch.isfinite(e2).all()


def test_matched_envelope_validation():
    bfactor, log_scale = _frames(n=4)
    k = torch.linspace(0, 0.3, 5)
    with pytest.raises(ValueError):
        matched_envelope(k, bfactor, log_scale, damage_bfactor=bfactor)
    with pytest.raises(ValueError):
        matched_envelope(
            k,
            bfactor,
            log_scale,
            damage_bfactor=bfactor[:3],
            damage_log_scale=log_scale[:3],
        )
