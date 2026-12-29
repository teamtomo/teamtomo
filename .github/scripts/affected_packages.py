"""Print the test paths a change needs, for ci.yml.

    affected_packages.py [--base REF] [--all]

A package is affected when a file under its directory changed, or when it depends
(through its dependencies, extras or dependency groups) on an affected package,
transitively. Prints the affected package directories and the root tests/,
space-separated; "." when everything must be tested (a lockfile, root
configuration, CI or scripts/ change, a file this script doesn't recognise, or
--all); nothing when no tests are needed (only documentation changed).
"""

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

# A change here can affect any package's tests.
GLOBAL = (
    "uv.lock",
    "pyproject.toml",  # the root one: pytest configuration and warning policy
    "conftest.py",
    ".python-version",
    ".github/workflows/ci.yml",
    ".github/scripts/affected_packages.py",
    "src/",  # the teamtomo meta-package
    "scripts/",  # tests/ tests some of them
)
# The root tests, run with any package: they import every package through the
# meta-package, which a package's tests never do.
ROOT_TESTS = "tests"
# A change here can't affect any test: documentation and the other workflows
# (GLOBAL is checked first).
NOT_TESTED = (
    ".md",
    "docs/",
    "notes/",
    "zensical.toml",
    "LICENSE",
    "CITATION.cff",
    ".github/",
)


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(requirement: str) -> str:
    return normalize(re.split(r"[\s<>=!~;\[@(]", requirement.strip(), maxsplit=1)[0])


def workspace() -> tuple[dict[str, Path], dict[str, set[str]]]:
    """Each package's directory, and the workspace packages it depends on."""
    root = tomllib.loads(Path("pyproject.toml").read_text())
    paths: dict[str, Path] = {}
    requirements: dict[str, set[str]] = {}
    for pattern in root["tool"]["uv"]["workspace"]["members"]:
        for pyproject in sorted(Path(".").glob(f"{pattern}/pyproject.toml")):
            data = tomllib.loads(pyproject.read_text())
            project = data["project"]
            reqs = list(project.get("dependencies", []))
            for extra in project.get("optional-dependencies", {}).values():
                reqs += extra
            for group in data.get("dependency-groups", {}).values():
                reqs += [r for r in group if isinstance(r, str)]  # not include-group
            name = normalize(project["name"])
            paths[name] = pyproject.parent
            requirements[name] = {requirement_name(r) for r in reqs}
    deps = {name: reqs & paths.keys() - {name} for name, reqs in requirements.items()}
    return paths, deps


def with_dependents(seeds: set[str], deps: dict[str, set[str]]) -> set[str]:
    """The seeds and every package that depends on one of them, transitively."""
    dependents = {
        name: {other for other, ds in deps.items() if name in ds} for name in deps
    }
    selected, todo = set(seeds), list(seeds)
    while todo:
        for dependent in dependents[todo.pop()] - selected:
            selected.add(dependent)
            todo.append(dependent)
    return selected


def affected(
    changed: list[str], paths: dict[str, Path], deps: dict[str, set[str]]
) -> set[str] | None:
    """The affected packages, or None when everything must be tested."""
    seeds = set()
    for file in changed:
        owner = next(
            (n for n, p in paths.items() if file.startswith(f"{p.as_posix()}/")), None
        )
        if owner is not None:
            if not file.endswith(".md"):
                seeds.add(owner)
        elif (
            file.startswith(GLOBAL)
            or not file.endswith(NOT_TESTED)
            and not file.startswith(NOT_TESTED)
        ):
            return None
    return with_dependents(seeds, deps)


def pytest_paths(
    changed: list[str], paths: dict[str, Path], deps: dict[str, set[str]]
) -> list[str]:
    """The pytest paths for the changed files: ["."] for everything, [] for none."""
    selected = affected(changed, paths, deps)
    if selected is None:
        return ["."]
    if not selected:
        return []
    return sorted(paths[name].as_posix() for name in selected) + [ROOT_TESTS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--base",
        default="origin/main",
        help="compare HEAD with its merge base with this ref",
    )
    parser.add_argument("--all", action="store_true", help="test everything")
    args = parser.parse_args()

    paths, deps = workspace()
    if args.all:
        selected = ["."]
    else:
        diff = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                "--no-renames",
                "--merge-base",
                args.base,
                "HEAD",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        selected = pytest_paths(diff.stdout.split(), paths, deps)

    print(" ".join(selected) or "no tests", file=sys.stderr)
    print(" ".join(selected))


if __name__ == "__main__":
    main()
