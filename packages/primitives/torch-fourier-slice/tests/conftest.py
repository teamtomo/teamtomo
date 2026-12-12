import torch
from pytest import fixture
from teamtomo_mojo_utils import fallback


@fixture
def cube() -> torch.Tensor:
    volume = torch.zeros((32, 32, 32))
    volume[8:24, 8:24, 8:24] = 1
    volume[16, 16, 16] = 32
    return volume


@fixture(autouse=True)
def _fresh_fallback_warnings(monkeypatch):
    """Each test sees the once-per-process fallback warnings afresh, and the
    TEAMTOMO_MOJO_QUIET / _STRICT settings of the environment don't apply."""
    monkeypatch.setattr(fallback, "_warned", set())
    monkeypatch.delenv(fallback.QUIET_ENV, raising=False)
    monkeypatch.delenv(fallback.STRICT_ENV, raising=False)
