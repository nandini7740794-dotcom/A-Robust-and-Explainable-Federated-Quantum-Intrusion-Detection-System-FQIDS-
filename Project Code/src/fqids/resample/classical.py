"""Classical imbalance strategies per client (I11 step 6.1, S4 §7, rules E13).

Strategies: none, class_weights, smote, adasyn. Rules, applied to one client's data:
1. minority = the smaller class; equal classes → no minority → nothing done;
2. SMOTE/ADASYN: minority/majority ≥ ratio already → skipped (``already_balanced``);
3. minority count 0 → nothing (``no_minority``); SMOTE/ADASYN with fewer than
   ``resample.min_rows_smote`` minority rows → nothing (``too_few``);
4. class_weights: w_c = n / (2·n_c), X unchanged;
5. SMOTE/ADASYN: imblearn with ``sampling_strategy=ratio``, ``random_state`` drawn from rng;
   if ADASYN cannot run (no majority neighbours) → nothing, logged ``adasyn_failed`` (I1 F5).
Returns ``(X2, y2, sample_weight, log)``; original rows come first and are unchanged.
"""
import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE

from fqids.config import load_defaults

STRATEGIES = ("none", "class_weights", "smote", "adasyn")


def minority_info(y):
    """Return (minority label or None, minority count, majority count) for binary y."""
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) == 1:
        return None, 0, int(counts[0])
    if counts[0] == counts[1]:
        return None, int(counts[0]), int(counts[1])
    i = int(np.argmin(counts))
    return labels[i], int(counts[i]), int(counts[1 - i])


def _log(strategy, ratio, status, n_min, n_maj, n_synth=0):
    """Build the per-client log record."""
    return {"strategy": strategy, "ratio": ratio, "status": status,
            "n_minority": n_min, "n_majority": n_maj, "n_synthetic": n_synth}


def class_weights(y):
    """Per-row weights w_c = n / (2·n_c)."""
    labels, counts = np.unique(y, return_counts=True)
    w = {c: len(y) / (2 * n) for c, n in zip(labels, counts)}
    return np.array([w[v] for v in y], dtype=float)


def resample(X, y, strategy, ratio, rng):
    """Apply one imbalance strategy to a client's (X, y); see the module docstring."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    cfg = load_defaults()["resample"]
    X, y = np.asarray(X), np.asarray(y)
    minority, n_min, n_maj = minority_info(y)
    if strategy == "none":
        return X, y, None, _log(strategy, ratio, "none", n_min, n_maj)
    if n_min == 0:
        return X, y, None, _log(strategy, ratio, "no_minority", n_min, n_maj)
    if minority is None:
        return X, y, None, _log(strategy, ratio, "equal_classes", n_min, n_maj)
    if strategy == "class_weights":
        return X, y, class_weights(y), _log(strategy, ratio, "weighted", n_min, n_maj)
    if n_min / n_maj >= ratio:
        return X, y, None, _log(strategy, ratio, "already_balanced", n_min, n_maj)
    if n_min < cfg["min_rows_smote"]:
        return X, y, None, _log(strategy, ratio, "too_few", n_min, n_maj)
    seed = int(rng.integers(2**31 - 1))
    k = cfg["min_rows_smote"] - 1
    sampler = (SMOTE(sampling_strategy=ratio, k_neighbors=k, random_state=seed) if strategy == "smote"
               else ADASYN(sampling_strategy=ratio, n_neighbors=k, random_state=seed))
    try:
        X2, y2 = sampler.fit_resample(X, y)
    except (RuntimeError, ValueError) as e:
        # ADASYN only (I1 F5): no majority neighbours (RuntimeError), or the per-row rounding of a very small
        # deficit gives 0 rows ("No samples will be generated", ValueError; near-balanced UNSW at ratio 1.0).
        if strategy != "adasyn" or (isinstance(e, ValueError) and "No samples will be generated" not in str(e)):
            raise
        return X, y, None, _log(strategy, ratio, "adasyn_failed", n_min, n_maj)
    return X2, y2, None, _log(strategy, ratio, "resampled", n_min, n_maj, len(y2) - len(y))
