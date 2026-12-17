from pathlib import Path

import pytest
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


_TESTS = Path(__file__).parent


def pytest_collection_modifyitems(items):
    """Ignore, in this package's tests only, warnings that point at their caller
    (so the root configuration can't scope them to the package by module).

    - Calls the kernels can't serve are tested on purpose (tests/test_backend.py
      checks the warning itself), so a MojoSlowCallWarning isn't an error.
    - torch 2.10-2.12's own rfftn on mps warns about resizing its output, also
      from autograd (fixed in 2.13); drop once the lock has torch >= 2.13.

    Prepended, so a test's own filterwarnings marks still win.
    """
    ignore = pytest.mark.filterwarnings(
        "ignore::teamtomo_mojo_utils.MojoSlowCallWarning",
        "ignore:An output with one or more elements was resized:UserWarning",
    )
    for item in items:
        if _TESTS in item.path.parents:
            item.add_marker(ignore, append=False)
