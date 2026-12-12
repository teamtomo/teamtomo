"""Fixtures: see also eerfile_test_data."""

import pytest
from eerfile_test_data import movie, real_movie
from teamtomo_mojo_utils import fallback

__all__ = ["movie", "real_movie"]


@pytest.fixture(autouse=True)
def _fresh_fallback_warnings(monkeypatch):
    """Each test sees the once-per-process fallback warnings afresh, and the
    TEAMTOMO_MOJO_QUIET / _STRICT settings of the environment don't apply."""
    monkeypatch.setattr(fallback, "_warned", set())
    monkeypatch.delenv(fallback.QUIET_ENV, raising=False)
    monkeypatch.delenv(fallback.STRICT_ENV, raising=False)
