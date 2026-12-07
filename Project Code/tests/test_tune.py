"""Tests for the tuning script's building blocks (I11 step 9.3)."""
import sys

import numpy as np

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.models.qnn import QNN
from fqids.resample.qgan import PatchGenerator

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from tune import augment, fold_data, qnn_grid, tune_classical  # noqa: E402

CFG = load_defaults()


def toy_folds(n_folds=2, n=200, k=6):
    """Toy CV folds."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n_folds):
        X = rng.uniform(0, np.pi, (n, k))
        y = (X[:, 0] > np.pi / 2).astype(int)
        out.append((X[:150], y[:150], X[150:], y[150:]))
    return out


def test_qnn_grid_is_18():
    """lr × batch × ratio = 3 × 3 × 2 = 18 configurations."""
    assert len(qnn_grid(CFG)) == 18


def test_tune_classical_table():
    """One row per trial with fold losses, mean, std and AUC; deterministic for a seed."""
    a = tune_classical("lr", toy_folds(), 3, seed=0)
    b = tune_classical("lr", toy_folds(), 3, seed=0)
    assert len(a) == 3 and {"params", "fold_val_loss", "mean_val_loss", "mean_val_auc"} <= set(a)
    assert a.equals(b)


def test_augment_rules():
    """QGAN augmentation reaches the ratio; skipped when the ratio is already met."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (200, 6))
    y = np.r_[np.zeros(150, int), np.ones(50, int)]
    G = PatchGenerator(6, 4, 3, 0.1, np.random.default_rng(0))
    Xa, ya = augment(G, X, y, 1.0, np.random.default_rng(1), 50)
    assert (ya == 0).sum() == (ya == 1).sum() and Xa.shape[1] == 6
    Xb, yb = augment(G, X, y, 0.3, np.random.default_rng(1), 50)
    assert len(yb) == 200


def test_fold_data_uses_fold_chain():
    """Fold 0 data: train part = train_sub − fold, held = fold; fold-chain k columns."""
    Xtr, ytr, Xho, yho = fold_data(CFG, "unsw", 0)
    assert len(Xtr) == 14400 and len(Xho) == 3600 and Xtr.shape[1] == Xho.shape[1]
    assert Xtr.min() >= 0 and Xtr.max() <= np.pi
    assert QNN(Xtr.shape[1]).n_params() > 0
