"""Tests for the manuscript-alignment code of 2026-12-05: Table 10 controls, FedProx, rare held-out families."""
import numpy as np
import torch

from fqids.fl.client import Client, flat_params
from fqids.models.mlp import BoundedOutputMLP, MatchedMLP, SinusoidalMLP
from fqids.models.qnn import QNN
from fqids.privacy.dp import dp_step
from fqids.zeroday import all_family_recall, drop_family


def _p(k):
    return QNN(k, rng=np.random.default_rng(0)).n_params()


def test_control_parameter_counts():
    """Manuscript 4.3 / Table 10: sinusoidal MLP within 5% of P; bounded-output MLP = matched MLP + 2.
    UNSW-NB15: 195; CICIDS2017: 16-5-2-1 (100) + 2 → 102."""
    for k in (30, 16):
        P = _p(k)
        sin = SinusoidalMLP(k, P, np.random.default_rng(0))
        assert abs(sin.n_params() - P) / P <= 0.05 and sin.layers[0].in_features == 2 * k
        mlp, bnd = MatchedMLP(k, P, np.random.default_rng(0)), BoundedOutputMLP(k, P, np.random.default_rng(0))
        assert bnd.n_params() == mlp.n_params() + 2
    assert BoundedOutputMLP(30, _p(30), np.random.default_rng(0)).n_params() == 195
    assert BoundedOutputMLP(16, _p(16), np.random.default_rng(0)).n_params() == 102


def test_controls_forward_and_dp_step():
    """Outputs are probabilities; DP-SGD per-sample gradients work for both controls."""
    rng = np.random.default_rng(0)
    X = torch.as_tensor(rng.uniform(0, np.pi, (32, 16)))
    y = torch.as_tensor((rng.random(32) > 0.5).astype(float))
    for cls in (SinusoidalMLP, BoundedOutputMLP):
        m = cls(16, _p(16), np.random.default_rng(1))
        p = m(X)
        assert p.shape == (32,) and bool(((p > 0) & (p < 1)).all())
        before = flat_params(m)
        dp_step(m, X, y, 1.0, 1.0, 1000, 32, torch.optim.Adam(m.parameters(), lr=0.01), rng)
        assert not np.allclose(before, flat_params(m))


def test_fedprox_pulls_towards_global():
    """With a large mu the local update stays closer to the global weights than plain FedAvg (same data, same rng)."""
    rng = np.random.default_rng(0)
    X, y = rng.uniform(0, np.pi, (200, 16)), (rng.random(200) > 0.5).astype(int)
    g = MatchedMLP(16, _p(16), np.random.default_rng(1)).state_dict()
    norms = {}
    for mu in (0.0, 10.0):
        c = Client(0, X, y, MatchedMLP(16, _p(16), np.random.default_rng(1)))
        c.n_aug = len(y)
        norms[mu] = np.linalg.norm(c.train(g, 3, 0.05, 32, None, np.random.default_rng(2), prox_mu=mu))
    assert norms[10.0] < norms[0.0]


def test_fedprox_zero_mu_is_fedavg():
    """prox_mu = 0 gives exactly the FedAvg update."""
    rng = np.random.default_rng(0)
    X, y = rng.uniform(0, np.pi, (100, 16)), (rng.random(100) > 0.5).astype(int)
    g = MatchedMLP(16, _p(16), np.random.default_rng(1)).state_dict()
    ups = [Client(0, X, y, MatchedMLP(16, _p(16), np.random.default_rng(1))).train(g, 2, 0.05, 32, None,
                                                                                    np.random.default_rng(2), **kw)
           for kw in ({}, {"prox_mu": 0.0})]
    assert np.array_equal(ups[0], ups[1])


def test_rare_family_helpers():
    fam = np.array(["a", "b", "a", "c"])
    assert list(drop_family(np.arange(4), fam, "a")) == [1, 3]
    assert list(drop_family(np.array([1, 3]), fam, "a", required=False)) == [1, 3]
    r = all_family_recall(np.array([0.9, 0.2, 0.7]), "x", 0.5)
    assert r["heldout_k"] == 2 and r["heldout_n"] == 3 and abs(r["heldout_recall"] - 2 / 3) < 1e-12


def test_alignment_jobs():
    """Blocks 17-19 exist with the intended settings; FedProx 10-seed jobs wait for the mu selection if needed."""
    import sys
    from fqids.config import PROJECT_ROOT, load_defaults
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from make_jobs import build_jobs
    df = build_jobs(load_defaults())
    b = df[df["block"] >= 17]
    assert {"zd-xgb-Heartbleed", "zd-mlp-PortScan", "zd-qgan-Infiltration", "fedprox-mlp", "ctl-mlpsin",
            "ctl-mlpbounded-dir0.1", "ctl-mlpsin-dp1"} <= set(b["exp"])
    assert len(b[b["exp"] == "fedprox-mlp"]) == 20 and len(b[b["exp"].str.startswith("fedprox-sel")]) == 6
    assert (df[df["exp"].str.startswith("mia-nodp-sh")]["exp"].nunique()) == 8
