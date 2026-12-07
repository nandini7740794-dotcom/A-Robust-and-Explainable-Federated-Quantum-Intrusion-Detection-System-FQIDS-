"""Membership-inference attacks (I11 Phase 14, S4 §15, E24).

- Loss-threshold attack: score = −BCE(y, p) per row; members should have lower loss.
- Shadow attack: logistic regression on the sorted prediction vector [max(p, 1−p), min(p, 1−p)],
  trained on the shadows' "in" (their own chunk) vs "out" (rows from the other shadows' chunks)
  predictions, then applied to the target's members vs non-members.
Reported: ROC AUC, membership advantage max(TPR − FPR), TPR at FPR ≤ 1%.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

EPS = 1e-12


def attack_metrics(scores, is_member, fpr_level=0.01):
    """AUC, advantage and TPR@FPR for membership scores (higher = more likely a member)."""
    s, m = np.asarray(scores, dtype=float), np.asarray(is_member).astype(int)
    fpr, tpr, _ = roc_curve(m, s)
    ok = fpr <= fpr_level
    return {"auc": float(roc_auc_score(m, s)), "advantage": float(np.max(tpr - fpr)),
            "tpr_at_1fpr": float(tpr[ok].max()) if ok.any() else 0.0}


def loss_scores(y, p):
    """−BCE per row (the loss-threshold attack's membership score)."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def sorted_vector(p):
    """Sorted prediction vector of a binary classifier: [max(p, 1−p), min(p, 1−p)]."""
    p = np.asarray(p, dtype=float)
    return np.column_stack([np.maximum(p, 1 - p), np.minimum(p, 1 - p)])


def fit_shadow_attack(p_in, p_out):
    """Standardized logistic regression on shadow predictions: in → 1, out → 0 (lists of arrays, one per shadow).

    Standardizing matters: confidences sit in a narrow range, and unscaled LBFGS can stop at the zero
    solution (constant scores) when the in/out gap is small."""
    X = np.vstack([sorted_vector(p) for p in list(p_in) + list(p_out)])
    y = np.r_[np.ones(sum(len(p) for p in p_in)), np.zeros(sum(len(p) for p in p_out))]
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)


def out_rows(chunks, i, n, rng):
    """``n`` rows drawn without replacement from the chunks other than ``i``, excluding chunk ``i``'s own rows
    (chunks may overlap when there are more shadows than disjoint blocks): shadow i's "out" set."""
    pool = np.setdiff1d(np.concatenate([c for j, c in enumerate(chunks) if j != i]), chunks[i])
    return np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
