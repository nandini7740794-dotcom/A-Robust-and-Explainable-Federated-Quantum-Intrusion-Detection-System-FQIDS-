"""Tests for fqids.stats against scipy/statsmodels on toy data (I11 Phase 17)."""
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar

from fqids.stats import bootstrap_ci, cohens_d_paired, holm, mcnemar_exact, summarize, wilcoxon_paired


def test_wilcoxon_matches_scipy_and_handles_zero_diffs():
    a = np.array([0.81, 0.83, 0.80, 0.85, 0.82, 0.84, 0.79, 0.86, 0.83, 0.81])
    b = a - np.array([0.01, 0.02, -0.005, 0.03, 0.015, 0.01, 0.002, 0.025, 0.012, 0.008])
    assert wilcoxon_paired(a, b) == wilcoxon(a, b).pvalue
    assert wilcoxon_paired(a, a) == 1.0


def test_holm_matches_hand_computation():
    adj, rej = holm([0.01, 0.04, 0.03], 0.05)
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and list(rej) == [True, False, False]


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    v = np.arange(10.0)
    lo, hi = bootstrap_ci(v, 1000, np.random.default_rng(0))
    assert lo < v.mean() < hi
    assert (lo, hi) == bootstrap_ci(v, 1000, np.random.default_rng(0))
    s = summarize(v, 1000, np.random.default_rng(0))
    assert s["n"] == 10 and s["std"] == v.std(ddof=1) and (s["ci_lo"], s["ci_hi"]) == (lo, hi)


def test_cohens_d_paired():
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.5, 1.0, 2.5, 3.0])
    d = a - b
    assert cohens_d_paired(a, b) == d.mean() / d.std(ddof=1)
    assert cohens_d_paired(a, a) == 0.0


def test_mcnemar_exact_matches_statsmodels():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    pa = np.where(rng.random(300) < 0.85, y, 1 - y)
    pb = np.where(rng.random(300) < 0.75, y, 1 - y)
    n01, n10, p = mcnemar_exact(y, pa, pb)
    ca, cb = pa == y, pb == y
    table = [[int((ca & cb).sum()), n01], [n10, int((~ca & ~cb).sum())]]
    assert np.isclose(p, mcnemar(table, exact=True).pvalue)
    assert mcnemar_exact(y, pa, pa)[2] == 1.0
