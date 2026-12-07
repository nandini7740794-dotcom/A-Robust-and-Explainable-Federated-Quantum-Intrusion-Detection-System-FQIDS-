"""Tests for the gradient attacks (I11 Phase 13): norm bound, valid projected rows, PGD ≥ FGSM."""
import numpy as np
import pandas as pd
import pytest
import torch

from fqids.attacks.gradient import ChainTorch, bce, fgsm, pgd, predict_angles, project
from fqids.models.qnn import QNN
from fqids.preprocess import Chain


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"pkts": rng.poisson(3, n).astype(float),                    # integer, non-negative
                       "bytes": rng.lognormal(5, 2, n),                              # heavy-tailed → log1p
                       "rate": rng.normal(0, 1, n),                                  # real, signed
                       "proto": rng.choice(["tcp", "udp", "icmp"], n),               # one-hot
                       "y": rng.integers(0, 2, n)})
    chain = Chain(n_components=4).fit(df, np.arange(300))
    ct = ChainTorch(chain)
    s = ct.standardized(df.iloc[300:])
    model = QNN(chain.k_, rng=np.random.default_rng(1))
    return chain, ct, s, df["y"].to_numpy()[300:].astype(float), model, df


def test_norm_bound_and_frozen_onehot(setup):
    chain, ct, s, y, model, _ = setup
    for eps in (0.01, 0.1):
        for adv in (fgsm(model, ct, s, y, eps), pgd(model, ct, s, y, eps, 5, np.random.default_rng(0))):
            d = adv - s
            assert np.abs(d).max() <= eps + 1e-12
            assert np.abs(d[:, ct.n_numeric:]).max() == 0  # one-hot columns frozen


def test_projection_gives_valid_rows(setup):
    chain, ct, s, y, model, _ = setup
    v = project(ct, fgsm(model, ct, s, y, 0.1) + 0.5 * ct.mask.numpy())  # push beyond the ball
    num = v[:, :ct.n_numeric] * chain.scaler_.scale_[:ct.n_numeric] + chain.scaler_.mean_[:ct.n_numeric]
    for j, col in enumerate(chain.numeric_):
        orig = np.expm1(num[:, j]) if col in chain.log_columns_ else num[:, j]
        assert orig.min() >= chain.orig_min_[col] - 1e-9 and orig.max() <= chain.orig_max_[col] + 1e-9
        if col in chain.nonneg_columns_:
            assert orig.min() >= -1e-9
        if col in chain.integer_columns_ and col not in chain.log_columns_:
            inside = (num[:, j] > chain.clip_low_[col]) & (num[:, j] < chain.clip_high_[col])
            assert np.allclose(orig[inside], np.round(orig[inside]))


def test_pgd_loss_at_least_fgsm(setup):
    chain, ct, s, y, model, _ = setup
    yt = torch.as_tensor(y)
    loss = lambda a: float(bce(torch.as_tensor(predict_angles(model, ct, a)), yt).mean())  # noqa: E731
    eps = 0.1
    assert loss(pgd(model, ct, s, y, eps, 20, np.random.default_rng(0))) >= loss(fgsm(model, ct, s, y, eps)) - 1e-9
    assert loss(fgsm(model, ct, s, y, eps)) >= loss(s)


def test_chain_torch_matches_chain(setup):
    chain, ct, s, y, model, df = setup
    ang = ct.angles(torch.as_tensor(s)).numpy()
    assert np.allclose(ang, chain.transform(df.iloc[300:]), atol=1e-10)


def test_qgan_evasion_bound_and_learning(setup):
    """Generator δ respects ‖δ‖∞ ≤ ε_max on numeric columns only, and training lowers the target's attack probability."""
    from fqids.attacks.qgan_evasion import generate, train_evasion
    chain, ct, s, y, model, _ = setup
    cfgq = {"qubits": 4, "layers": 2, "lr_g": 0.05, "epochs": 15, "batch": 32}
    rng = np.random.default_rng(0)
    G, hist = train_evasion(model, ct, s, cfgq, 0.1, 0.1, rng)
    adv = generate(G, ct, s, np.random.default_rng(1))
    d = adv - s
    assert np.abs(d).max() <= 0.1 + 1e-12 and np.abs(d[:, ct.n_numeric:]).max() == 0
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert predict_angles(model, ct, adv).mean() < predict_angles(model, ct, s).mean()
