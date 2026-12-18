import math

import pytest
import torch

from torch_fourier_filter.dose_weight import (
    dose_weight_frame_chunk,
    dose_weight_movie,
    dose_weight_normalization_grid,
)
from torch_fourier_filter.envelopes import matched_envelope


def _frames(n=8, seed=0, b_scale=300.0):
    g = torch.Generator().manual_seed(seed)
    bfactor = -b_scale * torch.rand(n, generator=g, dtype=torch.float64)
    log_scale = -0.5 * torch.rand(n, generator=g, dtype=torch.float64)
    return bfactor, log_scale


def _weights(bfactor, log_scale, shape, pixel_size, **kwargs):
    """The normalised weights: dose weight a movie whose DFTs are all ones."""
    ones = torch.ones(
        bfactor.numel(), shape[0], shape[1] // 2 + 1, dtype=torch.complex64
    )
    return dose_weight_movie(
        ones,
        shape,
        pixel_size,
        frame_bfactors=bfactor,
        frame_log_scales=log_scale,
        **kwargs,
    ).real


def _frequency(shape, pixel_size):
    ky = torch.fft.fftfreq(shape[0])[:, None]
    kx = torch.fft.rfftfreq(shape[1])[None, :]
    return torch.sqrt(ky**2 + kx**2).double() / pixel_size


def _amplitudes(bfactor, log_scale, k):
    return torch.exp(bfactor[:, None] * k[None] ** 2 / 4 + log_scale[:, None])


def test_validation():
    movie = torch.ones(3, 8, 5, dtype=torch.complex64)
    with pytest.raises(ValueError):
        dose_weight_movie(
            movie, (8, 8), 1.0, frame_bfactors=torch.zeros(3), frame_log_scales=None
        )
    with pytest.raises(ValueError):
        dose_weight_movie(
            movie,
            (8, 8),
            1.0,
            frame_bfactors=torch.zeros(3),
            frame_log_scales=torch.zeros(2),
        )
    with pytest.raises(ValueError):
        dose_weight_movie(
            movie[:0],
            (8, 8),
            1.0,
            frame_bfactors=torch.zeros(0),
            frame_log_scales=torch.zeros(0),
        )
    with pytest.raises(ValueError):
        dose_weight_movie(
            movie,
            (8, 8),
            1.0,
            frame_bfactors=torch.tensor([0.0, math.nan, 0.0]),
            frame_log_scales=torch.zeros(3),
        )
    with pytest.raises(ValueError):  # one B-factor per frame
        dose_weight_movie(
            movie,
            (8, 8),
            1.0,
            frame_bfactors=torch.zeros(4),
            frame_log_scales=torch.zeros(4),
        )


def test_weights_are_normalised_and_match_the_model():
    bfactor, log_scale = _frames()
    shape, px = (16, 16), 1.3
    w = _weights(bfactor, log_scale, shape, px)
    assert w.shape == (8, 16, 9)
    assert torch.allclose((w**2).sum(0), torch.ones(16, 9), atol=1e-5)
    k = _frequency(shape, px)
    a = torch.exp(bfactor[:, None, None] * k**2 / 4 + log_scale[:, None, None])
    expected = a / torch.sqrt((a**2).sum(0))
    assert torch.allclose(w.double(), expected, atol=1e-5)


def test_bfactor_critical_exposure_is_a_special_case():
    """G&G with a B-factor critical exposure is frame B-factors -B * dose / 2."""
    shape, px, n, bfac = (16, 16), 1.2, 6, 30.0
    doses = 0.4 + 1.5 * torch.arange(1, n + 1)
    g = torch.Generator().manual_seed(4)
    movie = torch.fft.rfftn(torch.randn(n, *shape, generator=g), dim=(-2, -1))
    gg = dose_weight_movie(
        movie,
        shape,
        px,
        pre_exposure=0.4,
        dose_per_frame=1.5,
        crit_exposure_bfactor=bfac,
    )
    per_frame = dose_weight_movie(
        movie,
        shape,
        px,
        frame_bfactors=-bfac * doses / 2,
        frame_log_scales=torch.zeros(n),
    )
    assert torch.allclose(gg, per_frame, atol=1e-5)


def test_common_offset_cancels():
    bfactor, log_scale = _frames()
    assert torch.allclose(
        _weights(bfactor, log_scale, (12, 12), 1.0),
        _weights(bfactor - 123.0, log_scale + 0.7, (12, 12), 1.0),
        atol=1e-6,
    )


def test_equal_frames_get_equal_weights():
    w = _weights(torch.zeros(5), torch.zeros(5), (8, 8), 1.0)
    assert torch.allclose(w, torch.full_like(w, 1 / math.sqrt(5)))


def test_no_underflow_at_high_frequency():
    bfactor = torch.tensor([-3000.0, -3100.0, -3500.0, -4000.0])
    # |k| up to 1.4 / A: exp(-3000 k^2 / 4) underflows float32
    w = _weights(bfactor, torch.zeros(4), (32, 32), 0.5)
    assert torch.isfinite(w).all()
    assert torch.allclose((w**2).sum(0), torch.ones_like(w[0]), atol=1e-5)
    # the least damaged frame takes it all
    assert torch.allclose(w[0, 16, 16], torch.tensor(1.0), atol=1e-4)


def test_whole_chunked_and_streamed_agree():
    bfactor, log_scale = _frames(n=7, seed=3)
    shape, px = (20, 20), 1.1
    g = torch.Generator().manual_seed(1)
    movie = torch.fft.rfftn(torch.randn(7, *shape, generator=g), dim=(-2, -1))
    expected = movie * _weights(bfactor, log_scale, shape, px)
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
    Ne, normalization = dose_weight_normalization_grid(
        shape,
        px,
        n_frames=7,
        chunk_size=2,
        frame_bfactors=bfactor,
        frame_log_scales=log_scale,
    )
    pieces = [
        dose_weight_frame_chunk(
            movie[s : s + 2],
            s,
            Ne,
            normalization,
            frame_bfactors=bfactor,
            frame_log_scales=log_scale,
        )
        for s in range(0, 7, 2)
    ]
    assert torch.allclose(torch.cat(pieces), expected, atol=1e-6)
    with pytest.raises(ValueError):  # frames past the end of the movie
        dose_weight_frame_chunk(
            movie[:3],
            5,
            Ne,
            normalization,
            frame_bfactors=bfactor,
            frame_log_scales=log_scale,
        )
    with pytest.raises(ValueError):
        dose_weight_normalization_grid(
            shape,
            px,
            n_frames=6,
            frame_bfactors=bfactor,
            frame_log_scales=log_scale,
        )


def test_chunk_in_place():
    bfactor, log_scale = _frames(n=3, seed=2)
    shape = (10, 10)
    movie = torch.fft.rfftn(torch.randn(3, *shape), dim=(-2, -1))
    Ne, normalization = dose_weight_normalization_grid(
        shape, 1.0, 3, frame_bfactors=bfactor, frame_log_scales=log_scale
    )
    kwargs = {"frame_bfactors": bfactor, "frame_log_scales": log_scale}
    expected = dose_weight_frame_chunk(movie, 0, Ne, normalization, **kwargs)
    out = dose_weight_frame_chunk(movie, 0, Ne, normalization, in_place=True, **kwargs)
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
        damage_bfactors=bfactor,
        damage_log_scales=log_scale,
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
        matched_envelope(k, bfactor, log_scale, damage_bfactors=bfactor)
    with pytest.raises(ValueError):
        matched_envelope(
            k,
            bfactor,
            log_scale,
            damage_bfactors=bfactor[:3],
            damage_log_scales=log_scale[:3],
        )
