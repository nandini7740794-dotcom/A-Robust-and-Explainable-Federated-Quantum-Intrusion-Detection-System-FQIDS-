"""Quality of synthetic minority data on held-out real data (I11 step 6.4, S4 §7).

TSTR (logistic regression trained on synthetic minority + real majority, tested on
held-out real rows), per-feature two-sample KS statistic, per-feature Jensen–Shannon
divergence (``metrics.js_bins`` bins, base 2, so in [0, 1]) and a classifier two-sample
test (logistic regression, ``cv_folds``-fold ROC-AUC; 0.5 = indistinguishable).
"""
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from fqids.config import load_defaults, load_search_spaces


def _lr():
    """Logistic regression with max_iter from the LR search space."""
    return LogisticRegression(max_iter=load_search_spaces()["lr"]["max_iter"])


def ks_per_feature(real, synth):
    """KS statistic for every column."""
    return np.array([ks_2samp(real[:, j], synth[:, j]).statistic for j in range(real.shape[1])])


def js_per_feature(real, synth, bins=None):
    """Jensen–Shannon divergence (base 2) per column on shared histogram bins."""
    bins = bins or load_defaults()["metrics"]["js_bins"]
    out = []
    for j in range(real.shape[1]):
        lo, hi = min(real[:, j].min(), synth[:, j].min()), max(real[:, j].max(), synth[:, j].max())
        edges = np.linspace(lo, hi if hi > lo else lo + 1.0, bins + 1)
        p, _ = np.histogram(real[:, j], edges)
        q, _ = np.histogram(synth[:, j], edges)
        out.append(jensenshannon(p, q, base=2) ** 2)
    return np.array(out)


def c2st(real, synth, rng):
    """Classifier two-sample test: mean cross-validated ROC-AUC of LR separating real from synthetic."""
    X = np.vstack([real, synth])
    y = np.r_[np.zeros(len(real)), np.ones(len(synth))]
    cv = StratifiedKFold(load_defaults()["cv_folds"], shuffle=True, random_state=int(rng.integers(2**31 - 1)))
    return float(cross_val_score(_lr(), X, y, cv=cv, scoring="roc_auc").mean())


def tstr(synth_min, real_maj, minority_label, X_test, y_test):
    """Train LR on synthetic minority + real majority; score on held-out real data."""
    X = np.vstack([synth_min, real_maj])
    y = np.r_[np.full(len(synth_min), minority_label), np.full(len(real_maj), 1 - minority_label)]
    model = _lr().fit(X, y)
    prob = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    pred = model.predict(X_test)
    return {"roc_auc": float(roc_auc_score(y_test, prob)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "f1_minority": float(f1_score(y_test, pred, pos_label=minority_label))}


def quality_report(real_min_heldout, synth_min, real_maj, minority_label, X_test, y_test, rng):
    """All four measures: TSTR, KS (mean/max), JS (mean/max) and C2ST AUC."""
    ks, js = ks_per_feature(real_min_heldout, synth_min), js_per_feature(real_min_heldout, synth_min)
    return {"tstr": tstr(synth_min, real_maj, minority_label, X_test, y_test),
            "ks_mean": float(ks.mean()), "ks_max": float(ks.max()), "ks": ks.tolist(),
            "js_mean": float(js.mean()), "js_max": float(js.max()), "js": js.tolist(),
            "c2st_auc": c2st(real_min_heldout, synth_min, rng)}
