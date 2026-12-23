"""Tests for scripts/nep29.py against NEP 29's published support table."""

import importlib.util
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent / "scripts" / "nep29.py"
_spec = importlib.util.spec_from_file_location("nep29", _SCRIPT)
nep29 = importlib.util.module_from_spec(_spec)
sys.modules["nep29"] = nep29  # dataclasses look their module up here
_spec.loader.exec_module(nep29)

# NumPy X.Y.0 dates as the NEP's reference code lists them, plus later minors
# (PyPI). The NEP's dates differ from PyPI upload dates by a day for 1.16 and 2.0.
NUMPY = {
    (1, 14): date(2018, 1, 6),
    (1, 15): date(2018, 7, 23),
    (1, 16): date(2019, 1, 13),
    (1, 17): date(2019, 7, 26),
    (1, 18): date(2019, 12, 22),
    (1, 19): date(2020, 6, 20),
    (1, 20): date(2021, 1, 30),
    (1, 21): date(2021, 6, 22),
    (1, 22): date(2021, 12, 31),
    (1, 23): date(2022, 6, 22),
    (1, 24): date(2022, 12, 18),
    (1, 25): date(2023, 6, 17),
    (1, 26): date(2023, 9, 16),
    (2, 0): date(2024, 6, 15),
    (2, 1): date(2024, 8, 18),
    (2, 2): date(2024, 12, 8),
    (2, 3): date(2025, 6, 7),
    (2, 4): date(2025, 12, 20),
    (2, 5): date(2026, 6, 21),
}

# NEP 29's "Support Table", verbatim.
SUPPORT_TABLE = """
Jan 07, 2020 3.6+   1.15+
Jun 23, 2020 3.7+   1.15+
Jul 23, 2020 3.7+   1.16+
Jan 13, 2021 3.7+   1.17+
Jul 26, 2021 3.7+   1.18+
Dec 22, 2021 3.7+   1.19+
Dec 26, 2021 3.8+   1.19+
Jun 21, 2022 3.8+   1.20+
Jan 31, 2023 3.8+   1.21+
Apr 14, 2023 3.9+   1.21+
Jun 23, 2023 3.9+   1.22+
Jan 01, 2024 3.9+   1.23+
Apr 05, 2024 3.10+  1.23+
Jun 22, 2024 3.10+  1.24+
Dec 18, 2024 3.10+  1.25+
Apr 04, 2025 3.11+  1.25+
Jun 17, 2025 3.11+  1.26+
Sep 16, 2025 3.11+  2.0+
Apr 24, 2026 3.12+  2.0+
Jun 16, 2026 3.12+  2.1+
Aug 19, 2026 3.12+  2.2+
Dec 09, 2026 3.12+  2.3+
Apr 02, 2027 3.13+  2.3+
Apr 07, 2028 3.14+  2.3+
"""


def _version(s):
    return tuple(int(x) for x in s.rstrip("+").split("."))


def _rows():
    for line in SUPPORT_TABLE.strip().splitlines():
        month, day, year, py, np_ = line.replace(",", "").split()
        on = datetime.strptime(f"{month} {day} {year}", "%b %d %Y").date()
        yield on, _version(py), _version(np_)


ROWS = list(_rows())


def _floors(on):
    floors = nep29.compute_floors(on, NUMPY, nep29.NEP_29)
    return floors.python, floors.numpy


@pytest.mark.parametrize(("on", "python", "numpy"), ROWS, ids=str)
def test_support_table(on, python, numpy):
    assert _floors(on) == (python, numpy)


@pytest.mark.parametrize("i", range(1, len(ROWS)), ids=lambda i: str(ROWS[i][0]))
def test_drop_happens_exactly_on_the_table_date(i):
    """The day before each row, the previous row's minimums still hold."""
    on, *_ = ROWS[i]
    _, *previous = ROWS[i - 1]
    assert _floors(on - timedelta(days=1)) == tuple(previous)


def test_minimum_number_of_numpy_minors():
    """With no NumPy minor in the window, the latest 3 stay supported."""
    releases = {(1, minor): date(2000, minor + 1, 1) for minor in range(4)}
    floor = nep29.minimum_supported(releases, date(2010, 1, 1), timedelta(731), 3)
    assert floor == (1, 1)


def test_numpy_releases_from_pypi():
    pypi = {
        "releases": {
            "2.3.0": [{"upload_time_iso_8601": "2025-06-07T18:00:00.000000Z"}],
            "2.3.0rc1": [{"upload_time_iso_8601": "2025-05-01T00:00:00Z"}],
            "2.3.1": [{"upload_time_iso_8601": "2025-06-21T00:00:00Z"}],
            "2.4.0": [
                {"upload_time_iso_8601": "2025-12-21T00:00:00Z"},
                {"upload_time_iso_8601": "2025-12-20T09:00:00Z"},
            ],
            "9.9.0": [],  # yanked/empty
        }
    }
    assert nep29.numpy_releases_from_pypi(pypi) == {
        (2, 3): date(2025, 6, 7),
        (2, 4): date(2025, 12, 20),
    }


FLOORS = nep29.Floors(python=(3, 12), numpy=(2, 3), newest_python=(3, 15))

PYPROJECT = """\
[project]
requires-python = ">=3.11"
classifiers = [
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
]
dependencies = ["torch", "numpy", "numpydoc"]

[project.optional-dependencies]
a = [
    "numpy>=1.21.0,<3; python_version >= '3.12'",
    "numpy>=2.4",
]

[tool.ruff.lint]
pydocstyle = { convention = "numpy" }

[tool.mypy]
python_version = "3.10"
"""


def test_rewrite_pyproject():
    new, changes, problems = nep29.rewrite_pyproject(PYPROJECT, FLOORS)
    assert problems == ['"numpy>=2.4" excludes NumPy 2.3']  # stricter: reported
    assert 'requires-python = ">=3.12"' in new
    assert "Python :: 3.11" not in new
    assert "Python :: 3.12" in new
    assert 'dependencies = ["torch", "numpy>=2.3", "numpydoc"]' in new
    assert "\"numpy>=2.3,<3; python_version >= '3.12'\"" in new
    assert '"numpy>=2.4"' in new  # never lowered automatically
    assert 'python_version = "3.12"' in new
    assert 'convention = "numpy"' in new
    assert len(changes) == 5
    # idempotent
    assert nep29.rewrite_pyproject(new, FLOORS)[:2] == (new, [])


def test_rewrite_pyproject_keeps_a_stricter_package_floor():
    text = 'requires-python = ">=3.13"\n[tool.mypy]\npython_version = "3.11"\n'
    new, changes, problems = nep29.rewrite_pyproject(text, FLOORS)
    assert 'python_version = "3.13"' in new
    assert problems == ["requires-python >=3.13 excludes Python 3.12"]


def test_rewrite_pyproject_flags_a_ruff_target():
    _, changes, problems = nep29.rewrite_pyproject('target-version = "py312"\n', FLOORS)
    assert changes == []
    assert problems == ["drop ruff target-version; ruff reads requires-python"]


def test_rewrite_pyproject_reports_numpy_pins():
    text = 'dependencies = [\n    "numpy==2.2.0",\n]\n'
    new, changes, problems = nep29.rewrite_pyproject(text, FLOORS)
    assert new == text
    assert problems == ['"numpy==2.2.0" is pinned; cannot apply a lower bound']


def test_rewrite_workflow():
    text = (
        'python-version: ["3.11", "3.12", "3.13"]\n'
        # only the lowest and highest: the lowest moves up rather than going away
        'python-version: ["3.11", "3.13"]\n'
        'python-version: "3.11"\n'
        'python-version: "3.13"\n'
        "python-version: ${{ matrix.python-version }}\n"
    )
    new, changes, _ = nep29.rewrite_workflow(text, FLOORS)
    assert new == (
        'python-version: ["3.12", "3.13"]\n'
        'python-version: ["3.12", "3.13"]\n'
        'python-version: "3.12"\n'
        'python-version: "3.13"\n'
        "python-version: ${{ matrix.python-version }}\n"
    )
    assert len(changes) == 3


def test_rewrite_python_version_file_and_readme():
    assert nep29.rewrite_python_version_file("3.11\n", FLOORS)[0] == "3.12\n"
    assert nep29.rewrite_python_version_file("3.13\n", FLOORS)[1] == []
    assert nep29.rewrite_readme("- Python >= 3.11\n", FLOORS)[0] == "- Python >= 3.12\n"
