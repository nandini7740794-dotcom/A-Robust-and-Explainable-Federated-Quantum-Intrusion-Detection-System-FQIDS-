"""Tests for detection metrics against sklearn on a toy example (I11 step 9.1)."""
import numpy as np
import pytest
from sklearn import metrics as skm

from fqids.metrics import detection_metrics, ece

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
P = np.array([0.1, 0.4, 0.6, 0.2, 0.9, 0.3, 0.8, 0.7, 0.95, 0.05])
FAM = np.array(["BENIGN"] * 4 + ["DoS", "DoS", "Probe", "Probe", "Probe", "BENIGN"])
PRED = (P > 0.5).astype(int)


@pytest.fixture(scope="module")
def m():
    """Metrics on the toy example."""
    return detection_metrics(Y, P, FAM)


def test_against_sklearn(m):
    """Every scalar metric equals the sklearn value."""
    assert m["accuracy"] == pytest.approx(skm.accuracy_score(Y, PRED))
    assert m["precision"] == pytest.approx(skm.precision_score(Y, PRED))
    assert m["recall"] == pytest.approx(skm.recall_score(Y, PRED))
    assert m["f1_macro"] == pytest.approx(skm.f1_score(Y, PRED, average="macro"))
    assert m["f1_attack"] == pytest.approx(skm.f1_score(Y, PRED))
    assert m["roc_auc"] == pytest.approx(skm.roc_auc_score(Y, P))
    assert m["pr_auc"] == pytest.approx(skm.average_precision_score(Y, P))
    assert m["mcc"] == pytest.approx(skm.matthews_corrcoef(Y, PRED))
    assert m["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(Y, PRED))
    assert m["kappa"] == pytest.approx(skm.cohen_kappa_score(Y, PRED))
    assert m["brier"] == pytest.approx(skm.brier_score_loss(Y, P))


def test_rates_and_confusion(m):
    """Confusion matrix, FPR/FNR, G-mean and per-class precision/recall."""
    tn, fp, fn, tp = skm.confusion_matrix(Y, PRED).ravel()
    assert m["confusion_matrix"] == [[tn, fp], [fn, tp]]
    assert m["fpr"] == pytest.approx(fp / (fp + tn)) and m["fnr"] == pytest.approx(fn / (fn + tp))
    assert m["g_mean"] == pytest.approx(np.sqrt(tp / (tp + fn) * tn / (tn + fp)))
    assert m["per_class"]["0"]["recall"] == pytest.approx(skm.recall_score(Y, PRED, pos_label=0))
    assert m["per_class"]["0"]["precision"] == pytest.approx(skm.precision_score(Y, PRED, pos_label=0))


def test_per_family_and_ece(m):
    """Per-family detection rate and ECE by hand."""
    assert m["per_family_detection"] == {"BENIGN": 0.2, "DoS": 0.5, "Probe": 1.0}
    assert ece(np.array([0, 1]), np.array([0.2, 0.9]), 15) == pytest.approx(0.5 * 0.2 + 0.5 * 0.1)
    assert ece(Y, P, 15) == m["ece"] and 0 <= m["ece"] <= 1
