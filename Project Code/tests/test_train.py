"""Tests for the centralized training loop (I11 step 5.3)."""
import numpy as np
import torch

from fqids.config import load_defaults
from fqids.models.qnn import QNN
from fqids.train import evaluate_loss, train_centralized

CFG = load_defaults()


def separable(n, rng):
    """n points in [0, π]^4, label = x0 > π/2 (linearly separable)."""
    X = rng.uniform(0, np.pi, size=(n, 4))
    return X, (X[:, 0] > np.pi / 2).astype(float)


def test_qnn_learns_separable():
    """500 separable points: the QNN reaches val accuracy > 0.8."""
    rng = np.random.default_rng(0)
    X, y = separable(500, rng)
    Xv, yv = separable(200, rng)
    model = QNN(4, rng=np.random.default_rng(0))
    tun = CFG["tuning"]
    _, hist = train_centralized(model, X, y, Xv, yv, lr=CFG["qnn"]["lr_grid"][1], batch=CFG["smoke"]["batch"],
                                max_epochs=tun["max_epochs"], patience=tun["patience"], rng=rng)
    with torch.no_grad():
        acc = ((model(torch.from_numpy(Xv)) > CFG["metrics"]["threshold"]).double().numpy() == yv).mean()
    assert acc > 0.8
    assert len(hist) >= 1 and {"epoch", "train_loss", "val_loss"} <= set(hist[0])


def test_returns_best_weights_and_stops_early():
    """The model keeps the best-val-loss weights; training stops after `patience` epochs without gain."""
    rng = np.random.default_rng(1)
    X, y = separable(64, rng)
    Xv, yv = separable(64, rng)
    model = QNN(4, rng=np.random.default_rng(1))
    best, hist = train_centralized(model, X, y, Xv, yv, lr=0.05, batch=32, max_epochs=40, patience=2, rng=rng)
    best_val = min(h["val_loss"] for h in hist)
    assert abs(evaluate_loss(model, Xv, yv) - best_val) < 1e-12
    for key, val in best.items():
        assert torch.equal(model.state_dict()[key], val)
    last_best = min(range(len(hist)), key=lambda i: hist[i]["val_loss"])
    assert len(hist) == 40 or len(hist) - 1 - last_best == 2


def test_deterministic_and_weighted():
    """Same seeds → identical history; sample weights change the result."""
    def run(weight=None):
        rng = np.random.default_rng(2)
        X, y = separable(64, np.random.default_rng(3))
        model = QNN(4, rng=np.random.default_rng(4))
        return train_centralized(model, X, y, X, y, lr=0.01, batch=16, max_epochs=2, patience=5,
                                 sample_weight=weight, rng=rng)[1]
    assert run() == run()
    assert run() != run(weight=np.linspace(0.5, 2.0, 64))
