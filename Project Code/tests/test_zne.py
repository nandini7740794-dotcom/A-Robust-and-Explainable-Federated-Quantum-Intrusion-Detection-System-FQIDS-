"""Tests for fqids.noise.zne (I11 Phase 12)."""
import numpy as np
import pennylane as qml
import pytest
import torch

from fqids.models.qnn import QNN, float64_default
from fqids.noise.zne import (count_ops, extrapolate, extrapolation_weights, qnn_expvals, readout,
                             sample_shots)


def test_zero_noise_equals_statevector_model():
    """p = 0 on default.mixed (scale 1) gives the noise-free QNN output."""
    m = QNN(8, rng=np.random.default_rng(0))
    X = np.random.default_rng(1).normal(size=(6, 8))
    with torch.no_grad():
        ref = m.expval(X).numpy()
    assert np.allclose(qnn_expvals(m, X, 1, "depolarizing", 0.0), ref, atol=1e-10)


def test_folding_is_identity_without_noise_and_triples_gates():
    """Folding leaves the noise-free output unchanged; scale 3 has 3× the operations of scale 1."""
    m = QNN(8, rng=np.random.default_rng(0))
    X = np.random.default_rng(1).normal(size=(4, 8))
    assert np.allclose(qnn_expvals(m, X, 3), qnn_expvals(m, X, 1), atol=1e-10)
    assert count_ops(4, 2, 3, 3) == 3 * count_ops(4, 2, 3, 1)
    assert count_ops(4, 2, 3, 5) == 5 * count_ops(4, 2, 3, 1)


def test_extrapolation_weights_recover_polynomials():
    s = [1, 3, 5]
    assert np.allclose(extrapolation_weights(s, "richardson"), [15 / 8, -5 / 4, 3 / 8])
    quad = np.array([[2 + 0.3 * x - 0.05 * x * x] for x in s])
    line = np.array([[0.9 - 0.1 * x] for x in s])
    assert np.isclose(extrapolate(quad, s, "richardson")[0], 2.0)
    assert np.isclose(extrapolate(line, s, "linear")[0], 0.9)
    with pytest.raises(ValueError):
        extrapolation_weights(s, "cubic")


def test_zne_beats_unmitigated_on_rx_with_depolarizing():
    """1-qubit RX(θ) with depolarizing p = 0.05 after each folded gate: ZNE error < unmitigated error."""
    theta, p = 0.7, 0.05
    dev = qml.device("default.mixed", wires=1)

    def z_at(scale):
        @qml.qnode(dev)
        def c():
            qml.RX(theta, wires=0)
            for _ in range((scale - 1) // 2):
                qml.adjoint(qml.RX)(theta, wires=0)
                qml.RX(theta, wires=0)
            return qml.expval(qml.PauliZ(0))
        return float(qml.noise.insert(c, qml.DepolarizingChannel, p, position="all")())
    zs = np.array([[z_at(s)] for s in (1, 3, 5)])
    ideal = np.cos(theta)
    for method in ("richardson", "linear"):
        assert abs(extrapolate(zs, [1, 3, 5], method)[0] - ideal) < abs(zs[0, 0] - ideal)


def test_readout_and_shots():
    assert np.allclose(readout([1.0, -0.5, 0.0], 0.1), [0.8, -0.4, 0.0])
    z = np.full(200000, 0.3)
    est = sample_shots(z, 4096, np.random.default_rng(0))
    assert abs(est.mean() - 0.3) < 1e-3 and abs(est.var() - (1 - 0.09) / 4096) < 2e-5


def test_stratified_eval_rows():
    """The noise-sweep eval rows keep the class shares and are reproducible (E29)."""
    import sys
    from fqids.config import PROJECT_ROOT
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from noise_eval import stratified_rows
    y = np.r_[np.zeros(8000, int), np.ones(2000, int)]
    pos = stratified_rows(y, 1000, np.random.default_rng(0))
    assert len(pos) == 1000 and y[pos].sum() == 200 and len(np.unique(pos)) == 1000
    assert np.array_equal(pos, stratified_rows(y, 1000, np.random.default_rng(0)))


def test_combined_channel_matches_single_channels():
    """'combined' with γ = 0 equals depolarising alone; with p = γ = 0 it equals the noise-free value."""
    from fqids.models.qnn import QNN
    m = QNN(8, rng=np.random.default_rng(0))
    X = np.random.default_rng(1).uniform(0, np.pi, size=(4, 8))
    dep = qnn_expvals(m, X, 1, "depolarizing", 0.02)
    assert np.allclose(qnn_expvals(m, X, 1, "combined", (0.02, 0.0)), dep)
    assert np.allclose(qnn_expvals(m, X, 1, "combined", (0.0, 0.0)), qnn_expvals(m, X, 1))
    both = qnn_expvals(m, X, 1, "combined", (0.02, 0.002))
    assert not np.allclose(both, dep)
