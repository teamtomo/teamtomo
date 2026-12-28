"""Tests for the release scripts in .github/scripts."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def _in_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run from the root with the scripts importable, as the workflows do."""
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / ".github" / "scripts"))
    for name in ("get_all_packages", "release_preflight"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def test_preflight_expects_the_legs_ci_runs() -> None:
    """Deploy refuses every release if this count and the CI matrix disagree."""
    from release_preflight import EXPECTED_CI_LEGS

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    (versions,) = re.findall(r"^ +python-version: \[(.+)\]$", ci, flags=re.MULTILINE)
    assert len(versions.split(",")) == EXPECTED_CI_LEGS


def test_wip_packages_are_not_publishable() -> None:
    """Work-in-progress packages are tested but never released."""
    from get_all_packages import WIP_DIRECTORY, get_all_packages

    publishable = get_all_packages(publishable_only=True)
    assert "torch-so3" in publishable
    assert not [n for n, path in publishable.items() if WIP_DIRECTORY in path.parents]
