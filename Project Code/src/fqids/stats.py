"""Statistics for the results tables (I11 Phase 17, S4 §19).

S4 §19: "Paired Wilcoxon signed-rank (10 paired seeds) between FQIDS and each baseline on matched
splits, Holm correction across comparisons, McNemar on test predictions, 95% bootstrap confidence
intervals (1,000 resamples), and Cohen's d. Every table reports mean ± std over the same runs and
states what the ± means."

Conventions (stated in every table header by ``scripts/make_tables.py``):
- ± is the sample standard deviation (ddof = 1) over seeds;
- the 95% CI is a percentile bootstrap of the mean over the seed values (``stats.bootstrap`` resamples);
- Cohen's d is the paired d_z = mean(diff) / sd(diff);
- McNemar uses the exact binomial test on the discordant pairs (valid at any count).
"""
import numpy as np
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests


def summarize(values, n_boot, rng, level=0.95):
    """Mean, std (ddof = 1), and the percentile-bootstrap CI of the mean over seed values."""
    v = np.asarray(values, dtype=float)
    lo, hi = bootstrap_ci(v, n_boot, rng, level)
    return {"n": len(v), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "ci_lo": lo, "ci_hi": hi}


def bootstrap_ci(values, n_boot, rng, level=0.95):
    """Percentile bootstrap CI of the mean; ``rng`` is a np.random.Generator."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float("nan"), float("nan")
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def wilcoxon_paired(a, b):
    """Two-sided paired Wilcoxon signed-rank p-value; 1.0 when every difference is zero."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(a, b, alternative="two-sided").pvalue)


def holm(pvalues, alpha):
    """Holm-adjusted p-values and reject flags (statsmodels)."""
    p = np.asarray(pvalues, dtype=float)
    if len(p) == 0:
        return np.array([]), np.array([], dtype=bool)
    reject, adj, _, _ = multipletests(p, alpha=alpha, method="holm")
    return adj, reject


def cohens_d_paired(a, b):
    """Paired Cohen's d_z = mean(a − b) / sd(a − b); 0 if all differences are 0, nan if sd is 0 otherwise."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(d, 0):
        return 0.0
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def mcnemar_exact(y_true, pred_a, pred_b):
    """Exact McNemar test on the same test rows: (n_a_only_correct, n_b_only_correct, p)."""
    y, a, b = (np.asarray(x) for x in (y_true, pred_a, pred_b))
    if not (len(y) == len(a) == len(b)):
        raise ValueError("McNemar needs predictions on the same rows")
    ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(binomtest(n01, n, 0.5, alternative="two-sided").pvalue)
    return n01, n10, p
