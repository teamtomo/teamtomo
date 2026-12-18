from pathlib import Path

import pytest
from pytest import fixture
from teamtomo_mojo_utils import fallback


@fixture(autouse=True)
def _fresh_fallback_warnings(monkeypatch):
    """Each test sees the once-per-process fallback warnings afresh, and the
    TEAMTOMO_MOJO_QUIET / _STRICT settings of the environment don't apply."""
    monkeypatch.setattr(fallback, "_warned", set())
    monkeypatch.delenv(fallback.QUIET_ENV, raising=False)
    monkeypatch.delenv(fallback.STRICT_ENV, raising=False)


_TESTS = Path(__file__).parent


def pytest_collection_modifyitems(items):
    """Calls the kernels can't serve are tested on purpose (tests/test_fallback_rules.py
    checks the warning itself), so a MojoSlowCallWarning isn't an error here.

    The warning points at the caller, so the root configuration can't scope
    this ignore to the package by module. Prepended, so a test's own
    filterwarnings marks still win.
    """
    ignore = pytest.mark.filterwarnings(
        "ignore::teamtomo_mojo_utils.MojoSlowCallWarning"
    )
    for item in items:
        if _TESTS in item.path.parents:
            item.add_marker(ignore, append=False)
