"""Detection metrics for binary intrusion detection (I11 step 9.1, S4 §19 metric list).

Positive class = attack (1). ECE uses ``metrics.ece_bins`` equal-width bins on P(attack):
Σ_b |B_b|/n · |mean(y in B_b) − mean(p in B_b)|.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)

from fqids.config import load_defaults


def ece(y_true, y_prob, n_bins):
    """Expected calibration error of P(attack) over equal-width bins on [0, 1]."""
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(total)


def _safe_auc(fn, y, p):
    """AUC-type score, or None when only one class is present."""
    return float(fn(y, p)) if len(np.unique(y)) == 2 else None


def per_family_detection(y_pred, family):
    """Fraction of rows predicted as attack, per family (for BENIGN this is the false-alarm rate)."""
    return {str(f): float(y_pred[family == f].mean()) for f in np.unique(family)}


def detection_metrics(y_true, y_prob, family, threshold=None):
    """All S4 detection metrics as a JSON-serialisable dict."""
    cfg = load_defaults()["metrics"]
    thr = cfg["threshold"] if threshold is None else threshold
    y, p = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    pred = (p > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": thr, "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_attack": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(1 - tnr), "fnr": float(1 - tpr),
        "roc_auc": _safe_auc(roc_auc_score, y, p), "pr_auc": _safe_auc(average_precision_score, y, p),
        "mcc": float(matthews_corrcoef(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "kappa": float(cohen_kappa_score(y, pred)), "g_mean": float(np.sqrt(tpr * tnr)),
        "ece": ece(y, p, cfg["ece_bins"]), "brier": float(brier_score_loss(y, p)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "per_class": {str(c): {"precision": float(precision_score(y, pred, pos_label=c, zero_division=0)),
                               "recall": float(recall_score(y, pred, pos_label=c, zero_division=0))}
                      for c in (0, 1)},
        "per_family_detection": per_family_detection(pred, np.asarray(family).astype(str)),
    }
