# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Keep the minimum supported Python and NumPy versions in line with NEP 29.

https://numpy.org/neps/nep-0029-deprecation_policy.html

NEP 29: support every minor Python released in the prior 42 months (at least
the latest 2 minors) and every minor NumPy released in the prior 24 months (at
least the latest 3 minors). A version is dropped on ``release + window``, where
the windows are ``int(365 * 3.5 + 1)`` and ``int(365 * 2 + 1)`` days, as in the
NEP's own reference code.

Usage (from the repository root)::

    uv run scripts/nep29.py                     # print the minimums for today
    uv run scripts/nep29.py --date 2027-04-02   # ... for another date
    uv run scripts/nep29.py --check             # exit 1, listing every stale pin
    uv run scripts/nep29.py --apply             # rewrite the pins, then `uv lock`

Only the *floor* is managed: old versions are dropped from ``requires-python``,
classifiers, NumPy lower bounds, mypy ``python_version``, the CI matrix and
``.python-version``. Ruff has no pinned target: it reads ``requires-python``. A newly released Python is reported but never added,
because torch and max/mojo wheels decide when that is possible.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

Version = tuple[int, int]


@dataclass(frozen=True)
class Policy:
    name: str
    python_window: timedelta
    numpy_window: timedelta
    python_min_minors: int
    numpy_min_minors: int


NEP_29 = Policy(
    name="NEP 29",
    python_window=timedelta(days=int(365 * 3.5 + 1)),  # 42 months
    numpy_window=timedelta(days=int(365 * 2 + 1)),  # 24 months
    python_min_minors=2,
    numpy_min_minors=3,
)
SPEC_0 = Policy(  # https://scientific-python.org/specs/spec-0000/
    name="SPEC 0",
    python_window=timedelta(days=365 * 3),
    numpy_window=timedelta(days=365 * 2),
    python_min_minors=1,
    numpy_min_minors=1,
)

# The policy in force. Switching to SPEC 0 is this one line.
POLICY = NEP_29

# CPython X.Y.0 release dates (https://endoflife.date/python). Add a row each
# October; a stale table only matters for the "at least N minors" rule.
PYTHON_RELEASES: dict[Version, date] = {
    (3, 5): date(2015, 9, 13),
    (3, 6): date(2016, 12, 23),
    (3, 7): date(2018, 6, 27),
    (3, 8): date(2019, 10, 14),
    (3, 9): date(2020, 10, 5),
    (3, 10): date(2021, 10, 4),
    (3, 11): date(2022, 10, 24),
    (3, 12): date(2023, 10, 2),
    (3, 13): date(2024, 10, 7),
    (3, 14): date(2025, 10, 7),
    (3, 15): date(2026, 10, 9),
}


def numpy_releases_from_pypi(pypi_json: dict) -> dict[Version, date]:
    """X.Y.0 release dates (earliest file upload, UTC) from PyPI's JSON API."""
    releases = {}
    for version, files in pypi_json["releases"].items():
        match = re.fullmatch(r"(\d+)\.(\d+)\.0", version)
        if match and files:
            uploaded = min(f["upload_time_iso_8601"] for f in files)
            releases[(int(match[1]), int(match[2]))] = datetime.fromisoformat(
                uploaded.replace("Z", "+00:00")
            ).date()
    return releases


def fetch_numpy_releases() -> dict[Version, date]:
    with urllib.request.urlopen("https://pypi.org/pypi/numpy/json", timeout=30) as r:
        return numpy_releases_from_pypi(json.load(r))


def minimum_supported(
    releases: dict[Version, date], on: date, window: timedelta, min_minors: int
) -> Version:
    """Oldest minor still supported ``on`` a date: released less than ``window``
    ago, extended back so that at least ``min_minors`` minors are supported."""
    released = sorted(v for v, d in releases.items() if d <= on)
    in_window = sum(1 for v in released if releases[v] + window > on)
    return released[max(len(released) - max(in_window, min_minors), 0)]


@dataclass(frozen=True)
class Floors:
    python: Version
    numpy: Version
    newest_python: Version


def compute_floors(
    on: date, numpy_releases: dict[Version, date], policy: Policy = POLICY
) -> Floors:
    py = minimum_supported(
        PYTHON_RELEASES, on, policy.python_window, policy.python_min_minors
    )
    np_ = minimum_supported(
        numpy_releases, on, policy.numpy_window, policy.numpy_min_minors
    )
    newest = max(v for v, d in PYTHON_RELEASES.items() if d <= on)
    return Floors(python=py, numpy=np_, newest_python=newest)


# --- rewriting -------------------------------------------------------------
#
# Each rewriter takes a file's text and returns (new_text, changes, problems).
# `changes` are what --apply fixes; `problems` need a human (e.g. a pin that is
# *stricter* than the policy) and are reported by --check but never rewritten.


def _minor(s: str) -> int:
    return int(s.split(".")[1])


def rewrite_pyproject(text: str, floors: Floors) -> tuple[str, list[str], list[str]]:
    changes: list[str] = []
    problems: list[str] = []
    py_floor = floors.python[1]

    # requires-python = ">=3.X"
    match = re.search(r'^requires-python\s*=\s*">=\s*3\.(\d+)"', text, re.M)
    pkg_floor = py_floor
    if match:
        current = int(match[1])
        pkg_floor = max(current, py_floor)
        if current < py_floor:
            text = text.replace(match[0], f'requires-python = ">=3.{py_floor}"', 1)
            changes.append(f"requires-python >=3.{current} -> >=3.{py_floor}")
    elif re.search(r"^requires-python", text, re.M):
        problems.append('requires-python is not of the form ">=3.X"')

    # Python classifiers below the floor
    def drop_classifier(m: re.Match[str]) -> str:
        changes.append(f"drop classifier Python :: 3.{m[1]}")
        return ""

    text = re.sub(
        r'^[ \t]*"Programming Language :: Python :: 3\.(\d+)",?[ \t]*\n',
        lambda m: drop_classifier(m) if int(m[1]) < pkg_floor else m[0],
        text,
        flags=re.M,
    )

    # ruff reads its target from requires-python; a pinned one goes stale.
    if re.search(r"^target-version\s*=", text, re.M):
        problems.append("drop ruff target-version; ruff reads requires-python")

    # mypy python_version
    text = re.sub(
        r'^python_version\s*=\s*"3\.(\d+)"',
        lambda m: _bump(m, "mypy python_version 3.", "3.", pkg_floor, changes),
        text,
        flags=re.M,
    )

    # numpy requirements, wherever they are listed as an array item
    np_floor = f"{floors.numpy[0]}.{floors.numpy[1]}"

    def bump_numpy(m: re.Match[str]) -> str:
        req = m["req"]
        spec, sep, marker = req[len("numpy") :].partition(";")
        clauses = [c.strip() for c in spec.split(",") if c.strip()]
        if any(c.startswith(("==", "~=", "===")) for c in clauses):
            problems.append(f'"{req}" is pinned; cannot apply a lower bound')
            return m[0]
        lower = [c for c in clauses if c.startswith(">=")]
        if lower:
            bound = tuple(int(x) for x in lower[0][2:].strip().split(".")[:2])
            if bound > floors.numpy:
                problems.append(f'"{req}" excludes NumPy {np_floor}')
            if bound >= floors.numpy:
                return m[0]
            clauses.remove(lower[0])
        clauses.insert(0, f">={np_floor}")
        new = "numpy" + ",".join(clauses) + (sep + marker if sep else "")
        changes.append(f'"{req}" -> "{new}"')
        return m["pre"] + f'"{new}"'

    text = re.sub(
        r'(?P<pre>(?:[\[,]|^)[ \t]*)"(?P<req>numpy(?![\w.-])[^"]*)"',
        bump_numpy,
        text,
        flags=re.M,
    )

    if match and int(match[1]) > py_floor:
        problems.append(f"requires-python >=3.{match[1]} excludes Python 3.{py_floor}")
    return text, changes, problems


def _bump(m: re.Match[str], label: str, prefix: str, floor: int, changes: list) -> str:
    current = int(m[1])
    if current >= floor:
        return m[0]
    changes.append(f"{label}{current} -> {prefix}{floor}")
    return m[0].replace(f'"{prefix}{current}"', f'"{prefix}{floor}"')


def rewrite_workflow(text: str, floors: Floors) -> tuple[str, list[str], list[str]]:
    changes: list[str] = []
    floor = floors.python[1]

    # A version below the floor becomes the floor, so a matrix of only the lowest
    # and highest Python keeps testing the lowest.
    def filter_matrix(m: re.Match[str]) -> str:
        items = re.findall(r'"(3\.\d+)"', m[1])
        if all(_minor(v) >= floor for v in items):
            return m[0]
        kept = [
            f"3.{minor}" for minor in sorted({max(_minor(v), floor) for v in items})
        ]
        changes.append(f"matrix {items} -> {kept}")
        return m[0].replace(m[1], ", ".join(f'"{v}"' for v in kept))

    text = re.sub(r"python-version:\s*\[([^\]]*)\]", filter_matrix, text)
    text = re.sub(
        r'python-version:\s*"3\.(\d+)"',
        lambda m: _bump(m, "python-version 3.", "3.", floor, changes),
        text,
    )
    return text, changes, []


def rewrite_python_version_file(
    text: str, floors: Floors
) -> tuple[str, list[str], list[str]]:
    current = text.strip()
    if _minor(current) >= floors.python[1]:
        return text, [], []
    new = f"3.{floors.python[1]}"
    return text.replace(current, new), [f"{current} -> {new}"], []


def rewrite_readme(text: str, floors: Floors) -> tuple[str, list[str], list[str]]:
    changes: list[str] = []
    floor = floors.python[1]

    def bump(m: re.Match[str]) -> str:
        if int(m[1]) >= floor:
            return m[0]
        changes.append(f"{m[0]!r} -> Python >= 3.{floor}")
        return m[0][: -len(m[1])] + str(floor)

    return re.sub(r"Python\s*>=\s*3\.(\d+)", bump, text), changes, []


Rewriter = Callable[[str, Floors], tuple[str, list[str], list[str]]]


def targets() -> list[tuple[Path, Rewriter]]:
    files: list[tuple[Path, Rewriter]] = [
        (REPO_ROOT / "pyproject.toml", rewrite_pyproject)
    ]
    files += [
        (p, rewrite_pyproject)
        for p in sorted((REPO_ROOT / "packages").rglob("pyproject.toml"))
        if ".venv" not in p.parts
    ]
    files += [
        (p, rewrite_workflow)
        for p in sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml"))
    ]
    files.append((REPO_ROOT / ".python-version", rewrite_python_version_file))
    files += [(REPO_ROOT / "README.md", rewrite_readme)]
    files += [
        (p, rewrite_readme)
        for p in sorted((REPO_ROOT / "packages").rglob("README.md"))
        if ".venv" not in p.parts
    ]
    return [(p, f) for p, f in files if p.exists()]


def newest_python_notes(floors: Floors) -> list[str]:
    """A released Python missing from the CI matrix: reported, never added."""
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    matrix = re.search(r"python-version:\s*\[([^\]]*)\]", ci)
    tested = (
        {_minor(v) for v in re.findall(r'"(3\.\d+)"', matrix[1])} if matrix else set()
    )
    newest = floors.newest_python
    if tested and newest[1] > max(tested):
        released = PYTHON_RELEASES[newest].isoformat()
        return [
            f"note: Python 3.{newest[1]} (released {released}) is not in the CI "
            "matrix or classifiers; add it by hand once torch and max/mojo ship "
            "wheels for it"
        ]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 on stale pins")
    mode.add_argument("--apply", action="store_true", help="rewrite pins, re-lock")
    parser.add_argument("--no-lock", action="store_true", help="skip `uv lock`")
    args = parser.parse_args(argv)

    numpy_releases = fetch_numpy_releases()
    floors = compute_floors(args.date, numpy_releases)
    py, np_ = floors.python, floors.numpy
    print(
        f"{POLICY.name} on {args.date}: Python >= {py[0]}.{py[1]} "
        f"(next drop {PYTHON_RELEASES[py] + POLICY.python_window}), "
        f"NumPy >= {np_[0]}.{np_[1]} "
        f"(next drop {numpy_releases[np_] + POLICY.numpy_window})"
    )
    if github_output := os.environ.get("GITHUB_OUTPUT"):
        with open(github_output, "a") as f:
            f.write(f"python=3.{py[1]}\nnumpy={np_[0]}.{np_[1]}\n")
    if not (args.check or args.apply):
        return 0

    n_changes = n_problems = 0
    for path, rewrite in targets():
        old = path.read_text()
        new, changes, problems = rewrite(old, floors)
        rel = path.relative_to(REPO_ROOT)
        for change in changes:
            print(f"{rel}: {change}")
        for problem in problems:
            prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") else ""
            print(f"{prefix}{rel}: NEEDS A HUMAN: {problem}")
        n_changes += len(changes)
        n_problems += len(problems)
        if args.apply and new != old:
            if path.suffix == ".toml":
                tomllib.loads(new)  # never write a file that no longer parses
            path.write_text(new)
    for note in newest_python_notes(floors):
        print(note)

    if args.apply and n_changes and not args.no_lock:
        subprocess.run(["uv", "lock"], cwd=REPO_ROOT, check=True)
    print(f"{n_changes} stale pin(s), {n_problems} needing a human")
    # --apply succeeds even with problems, so the bump PR still opens.
    return 1 if args.check and (n_changes or n_problems) else 0


if __name__ == "__main__":
    sys.exit(main())
