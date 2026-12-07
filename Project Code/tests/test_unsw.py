"""Tests for the UNSW-NB15 loader (I11 step 1.1)."""
import pandas as pd
import pytest

from fqids.data.unsw import dedup_unsw, load_unsw


@pytest.fixture(scope="module")
def unsw34():
    """UNSW 34-feature variant (train, test)."""
    return load_unsw("34")


@pytest.fixture(scope="module")
def unsw42():
    """UNSW 42-feature variant (train, test)."""
    return load_unsw("42")


def test_unsw34_shapes(unsw34):
    """34-feature variant: (175341, 36) and (82332, 36)."""
    train, test = unsw34
    assert train.shape == (175341, 36)
    assert test.shape == (82332, 36)


def test_unsw42_shapes(unsw42):
    """42-feature variant (names swapped in the release): (175341, 44) and (82332, 44)."""
    train, test = unsw42
    assert train.shape == (175341, 44)
    assert test.shape == (82332, 44)


@pytest.mark.parametrize("variant", ["34", "42"])
def test_train_label_counts(variant, unsw34, unsw42):
    """Train y counts are {0: 56000, 1: 119341} for both variants."""
    train = (unsw34 if variant == "34" else unsw42)[0]
    assert train["y"].value_counts().to_dict() == {0: 56000, 1: 119341}


@pytest.mark.parametrize("variant", ["34", "42"])
def test_renames_and_types(variant, unsw34, unsw42):
    """id dropped; attack_cat/label renamed to family/y; categoricals are str."""
    for df in (unsw34 if variant == "34" else unsw42):
        assert "id" not in df and "attack_cat" not in df and "label" not in df
        assert {"family", "y"} <= set(df.columns)
        for col in ["proto", "service", "state", "family"]:
            assert df[col].map(type).eq(str).all()


# --- step 1.2: dedup ------------------------------------------------------
def test_dedup_logic_small():
    """In-file duplicates and train rows present in test are removed; test unchanged."""
    train = pd.DataFrame({"a": [1, 1, 2, 3], "y": [0, 0, 1, 1]})
    test = pd.DataFrame({"a": [3, 3, 4], "y": [1, 1, 0]})
    clean, test_out, log = dedup_unsw(train, test)
    assert clean.to_dict("list") == {"a": [1, 2], "y": [0, 1]}
    assert test_out.equals(test)
    assert log["train_exact_duplicates"] == 1 and log["train_rows_in_test_removed"] == 1
    assert log["test_exact_duplicates"] == 1


def test_dedup_unsw34(unsw34):
    """34: 175,341 → 96,822 → 95,251, y {0: 48355, 1: 46896}; duplicates 78,519 / 32,361."""
    train, test = unsw34
    clean, test_out, log = dedup_unsw(train, test)
    assert log["train_after_dedup"] == 96822
    assert len(clean) == 95251
    assert clean["y"].value_counts().to_dict() == {0: 48355, 1: 46896}
    assert log["train_exact_duplicates"] == 78519
    assert log["test_exact_duplicates"] == 32361
    assert test_out.equals(test)


def test_dedup_unsw42(unsw42):
    """42: 175,341 → 107,740 → 106,800; test unchanged."""
    train, test = unsw42
    clean, test_out, log = dedup_unsw(train, test)
    assert log["train_after_dedup"] == 107740
    assert len(clean) == 106800
    assert test_out.equals(test)
