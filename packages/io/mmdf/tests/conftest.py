from pathlib import Path

import pandas as pd
import pytest

import mmdf


@pytest.fixture(scope="session")
def test_data_directory() -> Path:
    return Path(__file__).parent.parent / "test_data"


@pytest.fixture(scope="session")
def ferritin_file(test_data_directory) -> Path:
    """PDB 1dat: one deposited ferritin chain, assembly 1 is the 24-mer."""
    return test_data_directory / "1dat.cif.gz"


@pytest.fixture(scope="session")
def ferritin_24mer(ferritin_file) -> pd.DataFrame:
    """The assembly of `ferritin_file`, read once: copy it before modifying it."""
    return mmdf.read(ferritin_file)


@pytest.fixture
def mock_pdb_cache(tmp_path, monkeypatch):
    """Use temporary directory as PDB cache for testing."""
    cache_dir = tmp_path / "pdb_cache"
    cache_dir.mkdir()

    def mock_get_cache_dir():
        return cache_dir

    monkeypatch.setattr("mmdf._pdb_utils.get_cache_dir", mock_get_cache_dir)

    return cache_dir
