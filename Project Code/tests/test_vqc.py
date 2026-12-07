"""Tests for the VQC-style baseline (I15, our configuration)."""
import numpy as np
import torch

from fqids.models.baselines.vqc import VQC
from fqids.train import train_centralized


def test_vqc_shape_params_and_first_four_columns():
    m = VQC(16, np.random.default_rng(0))
    assert m.n_params() == 4 * (3 + 1) + 2
    X = np.random.default_rng(1).uniform(0, np.pi, size=(6, 16))
    p = m(X).detach().numpy()
    assert p.shape == (6,) and ((p > 0) & (p < 1)).all()
    X2 = X.copy()
    X2[:, 4:] = 0.0  # only the first 4 PCA angles enter the circuit
    assert np.allclose(m(X2).detach().numpy(), p)


def test_vqc_learns_a_realisable_target():
    """Teacher-student: labels from another VQC (representable by construction); training lifts accuracy above 0.9."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(300, 8))
    teacher = VQC(8, np.random.default_rng(7), init_std=1.0)
    with torch.no_grad():
        t = teacher(X).numpy()
    y = (t > np.median(t)).astype(float)
    m = VQC(8, np.random.default_rng(1))
    with torch.no_grad():
        before = ((m(X).numpy() > 0.5) == y).mean()
    train_centralized(m, X[:240], y[:240], X[240:], y[240:], 0.05, 32, 30, 10, rng=np.random.default_rng(2))
    with torch.no_grad():
        after = ((m(X).numpy() > 0.5) == y).mean()
    assert after > 0.9 and after > before
