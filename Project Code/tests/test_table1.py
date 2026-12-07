"""Tests for Table 1 (I11 step 2.2): values equal the counts asserted in steps 1.2–2.1."""
import pandas as pd
import pytest

from fqids.config import PROJECT_ROOT, load_defaults

TABLE = PROJECT_ROOT / load_defaults()["paths"]["results"] / "table1.csv"


@pytest.fixture(scope="module")
def t1():
    """results/table1.csv written by ``python -m fqids.data.table1``."""
    return pd.read_csv(TABLE, dtype={"name": str}, keep_default_na=False)


def val(t1, dataset, stage, kind, name=""):
    """Look up one value."""
    hit = t1[(t1.dataset == dataset) & (t1.stage == stage) & (t1.kind == kind) & (t1.name == name)]
    assert len(hit) == 1, (dataset, stage, kind, name)
    return float(hit["value"].iloc[0])


ROWS = {
    ("unsw", "raw"): 175341, ("unsw", "cleaned"): 95251, ("unsw", "val"): 9526,
    ("unsw", "train_sub"): 20000, ("unsw", "unused"): 65725, ("unsw", "test"): 82332,
    ("unsw42", "cleaned"): 106800, ("unsw42", "val"): 10680, ("unsw42", "unused"): 76120,
    ("cicids", "cleaned"): 2520798, ("cicids", "subsample"): 138450, ("cicids", "pool"): 110760,
    ("cicids", "val"): 11076, ("cicids", "train_sub"): 20000, ("cicids", "unused"): 79684,
    ("cicids", "test"): 27690, ("cicids", "outside"): 2382348,
}


@pytest.mark.parametrize("key,n", ROWS.items())
def test_stage_rows(t1, key, n):
    """Row counts equal steps 1.1–2.1."""
    assert val(t1, *key, "rows") == n


def test_features(t1):
    """34 / 42 / 69 features (step 1.5)."""
    assert val(t1, "unsw", "train_sub", "features") == 34
    assert val(t1, "unsw42", "train_sub", "features") == 42
    assert val(t1, "cicids", "train_sub", "features") == 69


def test_class_and_family_counts(t1):
    """UNSW cleaned y (step 1.2), CICIDS benign (1.3) and rare subsample families (1.4)."""
    assert val(t1, "unsw", "cleaned", "class", "0") == 48355
    assert val(t1, "unsw", "cleaned", "class", "1") == 46896
    assert val(t1, "unsw", "raw", "class", "0") == 56000
    assert val(t1, "cicids", "cleaned", "family", "BENIGN") == 2095057
    assert val(t1, "cicids", "subsample", "family", "Heartbleed") == 11
    assert val(t1, "cicids", "subsample", "family", "Web Attack - Sql Injection") == 21
    assert val(t1, "cicids", "subsample", "family", "Infiltration") == 36


def test_notes(t1):
    """Duplicate counts, benign shares and the raw UNSW total (Q-o)."""
    assert val(t1, "unsw", "-", "note", "train_exact_duplicates") == 78519
    assert val(t1, "unsw", "-", "note", "test_exact_duplicates") == 32361
    assert val(t1, "unsw", "-", "note", "raw4_total_measured") == 2540047
    assert val(t1, "unsw", "-", "note", "raw4_total_S4") == 2540044
    assert val(t1, "cicids", "-", "note", "after_inf_nan_drop") == 2827876
    assert round(val(t1, "cicids", "-", "note", "benign_share_raw"), 3) == 0.803
    assert round(val(t1, "cicids", "-", "note", "benign_share_cleaned"), 3) == 0.831


def test_day_split_cover(t1):
    """Day-train + day-test = the 138,450-row subsample."""
    assert val(t1, "cicids_day", "day-train", "rows") + val(t1, "cicids_day", "day-test", "rows") == 138450
