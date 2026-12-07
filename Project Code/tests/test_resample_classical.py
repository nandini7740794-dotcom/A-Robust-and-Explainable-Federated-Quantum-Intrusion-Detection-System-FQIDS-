"""Tests for the classical resamplers (I11 step 6.1)."""
import numpy as np
import pytest

from fqids.resample.classical import class_weights, resample


def data(n_maj, n_min, k=5, seed=0, minority_label=1):
    """Gaussian blobs with n_maj majority rows and n_min minority rows."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (n_maj, k)), rng.normal(2, 1, (n_min, k))])
    y = np.r_[np.full(n_maj, 1 - minority_label), np.full(n_min, minority_label)]
    return X, y


@pytest.mark.parametrize("strategy", ["smote", "adasyn"])
def test_ratio_one_balances(strategy):
    """ratio 1.0 → classes balanced; synthetic count logged."""
    X, y = data(300, 60)
    X2, y2, w, log = resample(X, y, strategy, 1.0, np.random.default_rng(0))
    assert (y2 == 0).sum() == (y2 == 1).sum()
    assert log["status"] == "resampled" and log["n_synthetic"] == len(y2) - len(y) > 0
    assert w is None


@pytest.mark.parametrize("strategy", ["smote", "adasyn"])
def test_ratio_already_met(strategy):
    """minority/majority ≥ ratio → unchanged and logged as already_balanced."""
    X, y = data(100, 60)
    X2, y2, _, log = resample(X, y, strategy, 0.5, np.random.default_rng(0))
    assert np.array_equal(X2, X) and np.array_equal(y2, y)
    assert log["status"] == "already_balanced" and log["n_synthetic"] == 0


@pytest.mark.parametrize("strategy", ["smote", "adasyn"])
def test_three_minority_rows(strategy):
    """3 minority rows → nothing done, logged as too_few."""
    X, y = data(100, 3)
    X2, y2, _, log = resample(X, y, strategy, 1.0, np.random.default_rng(0))
    assert np.array_equal(X2, X) and log["status"] == "too_few"


@pytest.mark.parametrize("strategy", ["smote", "adasyn"])
def test_original_rows_preserved(strategy):
    """The original rows come first, unchanged; new rows are all minority (here label 0)."""
    X, y = data(300, 60, minority_label=0)
    X2, y2, _, _ = resample(X, y, strategy, 0.5, np.random.default_rng(0))
    assert np.array_equal(X2[:len(X)], X) and np.array_equal(y2[:len(y)], y)
    assert (y2[len(y):] == 0).all() and len(y2) > len(y)


def test_class_weights():
    """w_c = n / (2 n_c); X unchanged; the weighted class totals are equal."""
    X, y = data(300, 100)
    X2, y2, w, log = resample(X, y, "class_weights", 1.0, np.random.default_rng(0))
    assert np.array_equal(X2, X)
    assert np.isclose(w[y == 0][0], 400 / 600) and np.isclose(w[y == 1][0], 400 / 200)
    assert np.isclose(w[y == 0].sum(), w[y == 1].sum())
    assert np.allclose(class_weights(y), w) and log["status"] == "weighted"


def test_no_minority_and_equal():
    """One class only → no_minority; equal classes → nothing done."""
    X, y = data(50, 0)
    assert resample(X, y, "smote", 1.0, np.random.default_rng(0))[3]["status"] == "no_minority"
    X, y = data(40, 40)
    out = resample(X, y, "class_weights", 1.0, np.random.default_rng(0))
    assert out[2] is None and out[3]["status"] == "equal_classes"


def test_deterministic():
    """Same rng seed → identical synthetic rows."""
    X, y = data(300, 60)
    a = resample(X, y, "smote", 1.0, np.random.default_rng(5))[0]
    b = resample(X, y, "smote", 1.0, np.random.default_rng(5))[0]
    assert np.array_equal(a, b)


def test_adasyn_separated_falls_back():
    """I1 F5: perfectly separated classes → ADASYN does nothing and logs adasyn_failed."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (100, 2)), rng.normal(50, 0.1, (20, 2))])
    y = np.r_[np.zeros(100, int), np.ones(20, int)]
    X2, y2, w, log = resample(X, y, "adasyn", 1.0, np.random.default_rng(0))
    assert np.array_equal(X2, X) and log["status"] == "adasyn_failed" and w is None
    assert resample(X, y, "smote", 1.0, np.random.default_rng(0))[3]["status"] == "resampled"


def test_adasyn_tiny_deficit_falls_back():
    """I1 F5 (extended 2026-11-21): near-balanced client (UNSW, ratio 1.0) where ADASYN would generate 0 rows
    raises in imblearn; we log adasyn_failed and leave the data unchanged (job 324)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 4))
    y = np.r_[np.zeros(1016, int), np.ones(984, int)]
    X[y == 1] += 0.5
    X2, y2, w, log = resample(X, y, "adasyn", 1.0, np.random.default_rng(0))
    assert log["status"] == "adasyn_failed" and np.array_equal(X2, X) and w is None
