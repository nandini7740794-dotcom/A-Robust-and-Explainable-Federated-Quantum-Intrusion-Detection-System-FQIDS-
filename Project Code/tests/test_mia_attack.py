"""Tests for the MIA attacks (I11 Phase 14: memorising model → AUC > 0.9; random scores → ≈ 0.5)."""
import numpy as np

from fqids.privacy.mia_attack import attack_metrics, fit_shadow_attack, loss_scores, out_rows, sorted_vector


def test_memorising_model_is_detected():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p_mem = np.where(y[:1000] == 1, 0.999, 0.001)              # members: confident and correct
    p_non = np.clip(rng.uniform(0.2, 0.8, 1000), 0, 1)          # non-members: unsure
    m = attack_metrics(loss_scores(y, np.r_[p_mem, p_non]), np.r_[np.ones(1000), np.zeros(1000)])
    assert m["auc"] > 0.9 and m["advantage"] > 0.8 and m["tpr_at_1fpr"] > 0.5


def test_random_scores_give_half():
    rng = np.random.default_rng(1)
    m = attack_metrics(rng.random(20000), np.r_[np.ones(10000), np.zeros(10000)])
    assert abs(m["auc"] - 0.5) < 0.02 and m["advantage"] < 0.05


def test_shadow_attack_learns_confidence_gap():
    rng = np.random.default_rng(2)
    p_in = [rng.choice([0.02, 0.98], 500) for _ in range(3)]
    p_out = [rng.uniform(0.3, 0.7, 500) for _ in range(3)]
    att = fit_shadow_attack(p_in, p_out)
    s = att.predict_proba(sorted_vector(np.r_[rng.choice([0.03, 0.97], 300), rng.uniform(0.3, 0.7, 300)]))[:, 1]
    assert attack_metrics(s, np.r_[np.ones(300), np.zeros(300)])["auc"] > 0.95


def test_out_rows_come_from_other_chunks():
    chunks = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30)]
    o = out_rows(chunks, 1, 10, np.random.default_rng(0))
    assert len(o) == 10 and not np.isin(o, chunks[1]).any() and len(np.unique(o)) == 10


def test_out_rows_exclude_own_rows_when_chunks_overlap():
    """With overlapping shadow sets, shadow i's "out" rows never include its own training rows."""
    from fqids.privacy.mia_attack import out_rows
    chunks = [np.arange(0, 50), np.arange(25, 75), np.arange(40, 90)]
    o = out_rows(chunks, 1, 30, np.random.default_rng(0))
    assert len(o) == 30 and not set(o) & set(chunks[1])
