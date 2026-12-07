"""Tests for the preprocessing chain (I11 step 3.1)."""
import numpy as np
import pandas as pd
import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.preprocess import Chain

CFG = load_defaults()
INTERIM = PROJECT_ROOT / CFG["paths"]["interim"]
SPLITS = PROJECT_ROOT / CFG["paths"]["splits"]


@pytest.fixture(scope="module")
def unsw():
    """UNSW-34 deduped train, official test, and the train_sub / val indices."""
    train = pd.read_parquet(INTERIM / "unsw34_train.parquet")
    test = pd.read_parquet(INTERIM / "unsw34_test.parquet")
    return train, test, np.load(SPLITS / "unsw_train_sub.npy"), np.load(SPLITS / "unsw_val.npy")


@pytest.fixture(scope="module")
def chain(unsw):
    """Chain fitted on UNSW train_sub with the default 94% variance."""
    train, _, idx, _ = unsw
    return Chain().fit(train, idx)


def test_output_in_range(unsw, chain):
    """Train, val and test outputs lie in [0, π] with shape (n, k) and no NaN."""
    train, test, idx, val = unsw
    for Z, n in ((chain.transform(train.iloc[idx]), len(idx)),
                 (chain.transform(train.iloc[val]), len(val)),
                 (chain.transform(test), len(test))):
        assert Z.shape == (n, chain.k_)
        assert not np.isnan(Z).any()
        assert Z.min() >= 0.0 and Z.max() <= np.pi


def test_int_components(unsw):
    """int n_components = 16 gives k = 16."""
    train, _, idx, _ = unsw
    assert Chain(n_components=16).fit(train, idx).k_ == 16


def test_variance_rule(chain):
    """k is the smallest count reaching pca_var on the stored explained-variance curve."""
    curve = chain.variance_curve_
    assert curve[chain.k_ - 1] >= CFG["preprocess"]["pca_var"]
    assert chain.k_ == 1 or curve[chain.k_ - 2] < CFG["preprocess"]["pca_var"]


def test_save_load_roundtrip(tmp_path, unsw, chain):
    """A saved and reloaded chain gives identical output."""
    _, test, _, _ = unsw
    path = tmp_path / "chain.pkl"
    chain.save(path)
    assert np.array_equal(Chain.load(path).transform(test), chain.transform(test))


def test_fit_index_stored(unsw, chain):
    """fit_index_ equals the indices passed to fit."""
    _, _, idx, _ = unsw
    assert np.array_equal(chain.fit_index_, idx)


def test_only_fit_rows_used(unsw, chain):
    """Changing rows outside the fit index does not change the fitted chain."""
    train, _, idx, val = unsw
    noisy = train.copy()
    num = noisy.select_dtypes("number").columns.drop("y")
    noisy[num] = noisy[num].astype("float64")  # avoid int8 overflow when perturbing
    noisy.loc[val, num] = noisy.loc[val, num] * 1000 + 7
    noisy.loc[val, "proto"] = "zzz"
    other = Chain().fit(noisy, idx)
    assert np.array_equal(other.transform(train.iloc[idx]), chain.transform(train.iloc[idx]))


def test_stored_metadata(chain):
    """One-hot groups (top-10 + other), log/int/non-negative columns and original min/max are stored."""
    assert set(chain.onehot_groups_) == {"proto", "service", "state"}
    for col, names in chain.onehot_groups_.items():
        assert names[-1] == f"{col}=other" and len(names) <= CFG["preprocess"]["topk_categories"] + 1
    assert len(chain.feature_names_) == len(chain.numeric_) + sum(map(len, chain.onehot_groups_.values()))
    assert set(chain.log_columns_) <= set(chain.nonneg_columns_)
    assert set(chain.integer_columns_) <= set(chain.numeric_)
    assert (chain.orig_max_ >= chain.orig_min_).all()


def test_onehot_not_clipped():
    """One-hot columns are never clipped: a 0.3%-frequency category keeps its 1.0 value."""
    n = 2000
    df = pd.DataFrame({"a": np.arange(n, dtype=float), "cat": ["x"] * (n - 6) + ["rare"] * 6, "y": 0})
    c = Chain(n_components=2).fit(df, np.arange(n))
    X = c._apply_clip(c._apply_log(c._encode(c._impute(df[c.input_columns_]))))
    rare = c.feature_names_.index("cat=rare")
    assert X[:, rare].max() == 1.0
    assert X[:, c.feature_names_.index("a")].max() < n - 1   # numeric column is clipped
