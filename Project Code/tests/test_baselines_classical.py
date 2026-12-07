"""Tests for the classical baselines (I11 step 9.2)."""
import numpy as np
import pytest

from fqids.config import load_search_spaces
from fqids.models.baselines.classical import MODELS, make_classical, prob_attack, sample_params

SPACES = load_search_spaces()


def data(n=200, k=8, seed=0):
    """n rows in [0, π]^k with a learnable label."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, np.pi, (n, k))
    return X, (X[:, 0] + X[:, 1] > np.pi).astype(int)


@pytest.mark.parametrize("name", MODELS)
def test_fits_200_rows(name):
    """Each model fits 200 rows (params drawn from its search space) and gives probabilities."""
    X, y = data()
    model = make_classical(name, sample_params(SPACES[name], np.random.default_rng(0)), seed=0)
    model.fit(X, y)
    p = prob_attack(model, X)
    assert p.shape == (200,) and np.all((p >= 0) & (p <= 1))
    assert ((p > 0.5) == y).mean() > 0.7


def test_sampler_respects_space():
    """Sampled values lie in their declared choices / ranges."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        xgb = sample_params(SPACES["xgb"], rng)
        assert xgb["n_estimators"] in SPACES["xgb"]["n_estimators"]
        assert 0.01 <= xgb["learning_rate"] <= 0.3 and 0.6 <= xgb["subsample"] <= 1.0
        rf = sample_params(SPACES["rf"], rng)
        assert rf["max_features"] in ("sqrt", 0.5) and rf["max_depth"] in (None, 10, 20, 40)
        mlp = sample_params(SPACES["mlp"], rng)
        assert mlp["hidden"] in SPACES["mlp"]["hidden"] and mlp["max_iter"] == 200


def test_deterministic():
    """Same seed → same predictions (XGB bit-identical; RF to 1e-12, parallel tree-sum order)."""
    X, y = data()
    for name in ("rf", "xgb"):
        params = sample_params(SPACES[name], np.random.default_rng(2))
        a = prob_attack(make_classical(name, params, 3).fit(X, y), X)
        b = prob_attack(make_classical(name, params, 3).fit(X, y), X)
        assert np.allclose(a, b, atol=1e-12, rtol=0)
