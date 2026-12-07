"""Tests for feature_columns (I11 step 1.0; real-data checks follow in step 1.5)."""
import pandas as pd
import pytest

from fqids.data.cicids import load_clean_cicids
from fqids.data.columns import feature_columns
from fqids.data.unsw import load_unsw

EXCLUDED = ["family", "y", "day", "id", "label", "Label", "attack_cat"]


def test_excluded_columns_never_returned():
    """None of the seven excluded columns is returned; the others are kept in order."""
    df = pd.DataFrame({c: [0] for c in ["dur", *EXCLUDED, "proto", "Flow Duration"]})
    assert feature_columns(df) == ["dur", "proto", "Flow Duration"]


def test_each_excluded_column_alone():
    """Each excluded column is dropped even when it is the only extra column."""
    for col in EXCLUDED:
        df = pd.DataFrame({"a": [1], col: [1]})
        assert feature_columns(df) == ["a"]


def test_no_excluded_columns_present():
    """A frame without excluded columns is returned unchanged."""
    df = pd.DataFrame({"a": [1], "b": [2]})
    assert feature_columns(df) == ["a", "b"]


# --- step 1.5: real-data checks -------------------------------------------
@pytest.mark.parametrize("variant,expected", [("34", 34), ("42", 42)])
def test_unsw_feature_count(variant, expected):
    """UNSW-34 has 34 feature columns, UNSW-42 has 42; no excluded column in either split."""
    for df in load_unsw(variant):
        cols = feature_columns(df)
        assert len(cols) == expected
        assert not set(cols) & set(EXCLUDED)


def test_cicids_feature_count():
    """CICIDS has 69 features (78 - 8 constant - 1 duplicate); Destination Port kept."""
    df, _ = load_clean_cicids()
    cols = feature_columns(df)
    assert len(cols) == 69
    assert not set(cols) & set(EXCLUDED)
    assert "Destination Port" in cols
