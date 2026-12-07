"""Tests for client partitions (I11 step 4.1)."""
import numpy as np
import pandas as pd
import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.partition import client_counts, partition, write_counts

FL = load_defaults()["fl"]
SCHEMES = ["iid", "dir0.5", "dir0.1", "qty0.5"]


@pytest.fixture(scope="module")
def y():
    """Labels of the real UNSW train_sub (20,000 rows)."""
    cfg = load_defaults()
    df = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interim"] / "unsw34_train.parquet", columns=["y"])
    return df["y"].to_numpy()[np.load(PROJECT_ROOT / cfg["paths"]["splits"] / "unsw_train_sub.npy")]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_disjoint_cover_and_min_size(scheme, y):
    """Parts are disjoint, cover every row exactly once, and each has ≥ min_client rows."""
    parts = partition(y, scheme, FL["clients"], np.random.default_rng(0))
    assert len(parts) == FL["clients"]
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
    assert min(len(p) for p in parts) >= FL["min_client"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_deterministic(scheme, y):
    """The same rng seed gives the same partition; another seed differs."""
    a = partition(y, scheme, FL["clients"], np.random.default_rng(3))
    b = partition(y, scheme, FL["clients"], np.random.default_rng(3))
    c = partition(y, scheme, FL["clients"], np.random.default_rng(4))
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    assert not all(np.array_equal(p, q) for p, q in zip(a, c))


def test_iid_is_stratified_and_equal(y):
    """IID: sizes differ by at most 1 and each client's class counts differ by at most 1 from n_c/clients."""
    parts = partition(y, "iid", FL["clients"], np.random.default_rng(0))
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1
    for c in np.unique(y):
        per = [(y[p] == c).sum() for p in parts]
        assert max(per) - min(per) <= 1


def test_dirichlet_is_skewed(y):
    """dir0.1 gives much more label skew than iid."""
    rng = np.random.default_rng(0)
    share = lambda parts: np.std([(y[p] == 1).mean() for p in parts])
    assert share(partition(y, "dir0.1", FL["clients"], rng)) > 5 * share(partition(y, "iid", FL["clients"], rng))


def test_redraw_happens_when_needed():
    """With few rows, dir0.1 needs more than one draw and still satisfies the minimum."""
    yy = np.repeat([0, 1], 1100)
    parts, draws = partition(yy, "dir0.1", FL["clients"], np.random.default_rng(0), return_draws=True)
    assert draws > 1 and min(len(p) for p in parts) >= FL["min_client"]


def test_bad_scheme():
    """Unknown schemes and α values outside the defaults are rejected."""
    with pytest.raises(ValueError):
        partition(np.zeros(10), "dir0.3", 2, np.random.default_rng(0))
    with pytest.raises(ValueError):
        partition(np.zeros(10), "foo", 2, np.random.default_rng(0))


def test_counts_csv(tmp_path, y):
    """Per-client counts CSV has one row per client and sums to n."""
    parts = partition(y, "qty0.5", FL["clients"], np.random.default_rng(0))
    write_counts(parts, y, tmp_path / "counts.csv")
    df = pd.read_csv(tmp_path / "counts.csv")
    assert len(df) == FL["clients"] and df["n"].sum() == len(y)
    assert (df["n_class0"] + df["n_class1"] == df["n"]).all()
    assert client_counts(parts, y).equals(df)
