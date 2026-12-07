"""Tests for the zero-day helpers (Phase 10 block 8)."""
import numpy as np
import pytest

from fqids.zeroday import drop_family, zeroday_metrics


def test_drop_family():
    """Removes exactly the family's rows from the index set; a missing family raises."""
    family = np.array(["Normal", "DoS", "Exploits", "DoS", "Normal"])
    assert drop_family([0, 1, 2, 3], family, "DoS").tolist() == [0, 2]
    with pytest.raises(ValueError):
        drop_family([0, 4], family, "DoS")


def test_zeroday_metrics_by_hand():
    """Recall on the held-out family and FPR on y = 0 rows."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    fam = np.array(["Normal"] * 4 + ["DoS", "DoS", "DoS", "Exploits"])
    prob = np.array([0.9, 0.1, 0.2, 0.3, 0.8, 0.4, 0.6, 0.1])
    m = zeroday_metrics(y, prob, fam, "DoS", 0.5)
    assert m == {"heldout_family": "DoS", "heldout_n": 3, "heldout_recall": pytest.approx(2 / 3),
                 "benign_n": 4, "benign_fpr": 0.25}
    with pytest.raises(ValueError):
        zeroday_metrics(y, prob, fam, "Worms", 0.5)
