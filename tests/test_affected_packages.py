"""Tests for .github/scripts/affected_packages.py, which picks a pull request's tests."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent / ".github" / "scripts" / "affected_packages.py"
_spec = importlib.util.spec_from_file_location("affected_packages", _SCRIPT)
affected_packages = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(affected_packages)

# A small workspace: core <- mid <- top, and a lone package nothing depends on.
PATHS = {
    "core": Path("packages/utils/core"),
    "mid": Path("packages/primitives/mid"),
    "top": Path("packages/algorithms/top"),
    "lone": Path("packages/io/lone"),
}
DEPS = {"core": set(), "mid": {"core"}, "top": {"mid"}, "lone": set()}

EVERYTHING = ["."]
NOTHING: list[str] = []


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        # A package change selects it, its dependents transitively, and tests/.
        (
            ["packages/utils/core/src/core/x.py"],
            [
                "packages/algorithms/top",
                "packages/primitives/mid",
                "packages/utils/core",
                "tests",
            ],
        ),
        (["packages/io/lone/tests/test_x.py"], ["packages/io/lone", "tests"]),
        (
            ["packages/io/lone/pyproject.toml", "packages/algorithms/top/src/t.py"],
            ["packages/algorithms/top", "packages/io/lone", "tests"],
        ),
        # Documentation and the other workflows need no tests.
        (["packages/io/lone/README.md"], NOTHING),
        (["docs/index.md", "notes/x.md", "zensical.toml"], NOTHING),
        ([".github/workflows/docs.yml"], NOTHING),
        ([], NOTHING),
        # Shared configuration, scripts/ (tests/ covers some), tests/ itself and
        # unrecognised files test everything.
        (["uv.lock"], EVERYTHING),
        (["pyproject.toml"], EVERYTHING),
        (["conftest.py"], EVERYTHING),
        ([".github/workflows/ci.yml"], EVERYTHING),
        ([".github/scripts/affected_packages.py"], EVERYTHING),
        (["src/teamtomo/__init__.py"], EVERYTHING),
        (["scripts/nep29.py"], EVERYTHING),
        (["tests/test_nep29.py"], EVERYTHING),
        (["Makefile"], EVERYTHING),
        (["packages/io/lone/x.py", "uv.lock"], EVERYTHING),
        # A package's own pyproject.toml is not the root one.
        (["packages/io/lone/pyproject.toml"], ["packages/io/lone", "tests"]),
        # A deleted package's directory is no longer in the workspace.
        (["packages/io/gone/src/gone.py"], EVERYTHING),
    ],
)
def test_pytest_paths(changed, expected):
    assert affected_packages.pytest_paths(changed, PATHS, DEPS) == expected


def test_workspace_finds_every_package_and_its_workspace_dependencies(
    monkeypatch, tmp_path
):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.uv.workspace]\nmembers = ["packages/*"]\n'
    )
    packages = {
        "core_pkg": "[project]\nname = 'Core_Pkg'\ndependencies = ['numpy>=2']\n",
        "mid": (
            "[project]\nname = 'mid'\ndependencies = ['core-pkg>=0.1']\n"
            "[project.optional-dependencies]\nplot = ['top']\n"
        ),
        "top": (
            "[project]\nname = 'top'\n"
            "[dependency-groups]\ntest = ['core.pkg', {include-group = 'dev'}]\n"
            "dev = ['pytest']\n"
        ),
    }
    for directory, pyproject in packages.items():
        (tmp_path / "packages" / directory).mkdir(parents=True)
        (tmp_path / "packages" / directory / "pyproject.toml").write_text(pyproject)
    monkeypatch.chdir(tmp_path)

    paths, deps = affected_packages.workspace()

    assert paths == {
        "core-pkg": Path("packages/core_pkg"),
        "mid": Path("packages/mid"),
        "top": Path("packages/top"),
    }
    assert deps == {"core-pkg": set(), "mid": {"core-pkg", "top"}, "top": {"core-pkg"}}
