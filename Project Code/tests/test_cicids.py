"""Tests for CICIDS2017 cleaning (I11 step 1.3)."""
import pytest

from fqids.data.cicids import day_from_filename, load_clean_cicids, normalise_family
from fqids.data.columns import feature_columns


@pytest.fixture(scope="module")
def cicids():
    """Cleaned CICIDS2017 frame and its log (reads the 8 raw CSVs, ~30 s)."""
    return load_clean_cicids()


def test_counts(cicids):
    """2,827,876 rows after inf/NaN drop; 2,520,798 after dedup."""
    df, log = cicids
    assert log["after_inf_nan_drop"] == 2827876
    assert len(df) == 2520798


def test_families_and_benign(cicids):
    """15 families; benign 2,095,057; y = family != BENIGN."""
    df, _ = cicids
    assert df["family"].nunique() == 15
    assert (df["family"] == "BENIGN").sum() == 2095057
    assert ((df["family"] != "BENIGN").astype(int) == df["y"]).all()


def test_columns(cicids):
    """Constant columns and the duplicate column are gone; Destination Port and day are kept."""
    df, log = cicids
    for col in log["dropped_columns"]:
        assert col not in df.columns
    assert "Destination Port" in df.columns
    assert set(df["day"].unique()) == {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"}
    assert all(c == c.strip() for c in df.columns)
    assert "Label" not in df.columns and "family" in df.columns
    assert len(log["dropped_columns"]) == 9


def test_web_attack_names(cicids):
    """The three Web Attack families carry the normalised names."""
    df, _ = cicids
    web = {f for f in df["family"].unique() if "Web Attack" in f}
    assert web == {"Web Attack - Brute Force", "Web Attack - XSS", "Web Attack - Sql Injection"}


def test_no_duplicate_feature_rows(cicids):
    """No two rows share feature values and family."""
    df, _ = cicids
    assert not df.duplicated(subset=feature_columns(df) + ["family"]).any()


def test_helpers():
    """Weekday parsing and Web Attack normalisation on raw strings."""
    assert day_from_filename("Wednesday-workingHours.pcap_ISCX.csv") == "Wednesday"
    assert normalise_family("Web Attack \x96 Brute Force") == "Web Attack - Brute Force"
    assert normalise_family("Web Attack ï¿½ Sql Injection") == "Web Attack - Sql Injection"
    assert normalise_family("DoS Hulk") == "DoS Hulk"
