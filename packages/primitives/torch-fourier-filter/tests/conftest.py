from pathlib import Path

import pytest
import torch


@pytest.fixture(autouse=True)
def set_default_device():
    with torch.device("cpu"):
        yield


_TESTS = Path(__file__).parent


def pytest_collection_modifyitems(items):
    """The deprecated CTF functions are still tested, so their FutureWarning isn't
    an error here.

    The warning points at the caller, so the root configuration can't scope
    this ignore to the package by module. Prepended, so a test's own
    filterwarnings marks still win.
    """
    ignore = pytest.mark.filterwarnings(
        "ignore:This function is deprecated:FutureWarning"
    )
    for item in items:
        if _TESTS in item.path.parents:
            item.add_marker(ignore, append=False)
