"""Tests for synthetic-data quality measures (I11 step 6.4)."""
import numpy as np

from fqids.resample.quality import c2st, js_per_feature, ks_per_feature, quality_report, tstr


def test_identical_samples():
    """Identical (exact-copy) samples: KS = 0 and JS = 0."""
    real = np.random.default_rng(0).normal(size=(400, 5))
    assert np.allclose(ks_per_feature(real, real.copy()), 0.0)
    assert np.allclose(js_per_feature(real, real.copy()), 0.0)


def test_c2st_same_distribution():
    """Identically distributed samples: C2ST ≈ 0.5 (|AUC − 0.5| < 0.05) for five seeds."""
    for seed in range(5):
        g = np.random.default_rng(seed)
        a, b = g.normal(size=(1000, 5)), g.normal(size=(1000, 5))
        assert abs(c2st(a, b, np.random.default_rng(1)) - 0.5) < 0.05


def test_c2st_exact_copies_documented():
    """Exact copies cannot be separated (AUC ≤ 0.5); CV twins bias it below 0.5 (~0.42, see review)."""
    real = np.random.default_rng(0).normal(size=(400, 5))
    assert c2st(real, real.copy(), np.random.default_rng(1)) <= 0.5


def test_different_samples():
    """Clearly shifted samples: KS and JS large, C2ST close to 1."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, (400, 3)), rng.normal(3, 1, (400, 3))
    assert ks_per_feature(a, b).min() > 0.8
    assert 0.5 < js_per_feature(a, b).min() <= 1.0
    assert c2st(a, b, np.random.default_rng(1)) > 0.95


def test_tstr_and_report():
    """Good synthetic data gives a high TSTR AUC; the report holds all four measures."""
    rng = np.random.default_rng(0)
    maj, mino = rng.normal(0, 1, (300, 3)), rng.normal(2, 1, (100, 3))
    synth = rng.normal(2, 1, (200, 3))
    X_test = np.vstack([rng.normal(0, 1, (100, 3)), rng.normal(2, 1, (100, 3))])
    y_test = np.r_[np.zeros(100, int), np.ones(100, int)]
    assert tstr(synth, maj, 1, X_test, y_test)["roc_auc"] > 0.9
    rep = quality_report(mino, synth, maj, 1, X_test, y_test, np.random.default_rng(1))
    assert {"tstr", "ks_mean", "js_mean", "c2st_auc"} <= set(rep)
    assert len(rep["ks"]) == len(rep["js"]) == 3
