import pytest

import mmdf


@pytest.mark.network
def test_read_from_pdb_id():
    """Test reading with 'pdb:' prefix (lowercase)."""
    df = mmdf.read("pdb:1crn")
    assert set(df["chain"]) == {"A"}
    assert df["residue_id"].nunique() == 46  # crambin
