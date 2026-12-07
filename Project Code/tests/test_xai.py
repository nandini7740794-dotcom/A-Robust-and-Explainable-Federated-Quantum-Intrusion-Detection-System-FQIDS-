"""Tests for fqids.xai.metrics and the SHAP setup (I11 Phase 15)."""
import numpy as np
import shap
import xgboost

from fqids.xai.metrics import (comp_suff, deletion_insertion, group_onehot, map_back, shap_mse, sparsity,
                               topk_jaccard)


def test_treeshap_local_accuracy_validates_shap_mse():
    """XGBoost TreeSHAP: local-accuracy gap < 1e-6 (validates the SHAP-MSE code)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] + X[:, 1] ** 2 > 1).astype(int)
    m = xgboost.XGBClassifier(n_estimators=20, max_depth=3, random_state=0).fit(X, y)
    ex = shap.TreeExplainer(m)
    phi = ex.shap_values(X[:50])
    margin = m.predict(X[:50], output_margin=True)
    assert shap_mse(margin, float(ex.expected_value), phi) < 1e-6


def test_map_back_preserves_sum_and_onehot_grouping():
    rng = np.random.default_rng(1)
    phi, W = rng.normal(size=(7, 3)), rng.normal(size=(3, 5))
    back = map_back(phi, W)
    assert back.shape == (7, 5) and np.allclose(back.sum(axis=1), phi.sum(axis=1))
    names = ["a", "b", "p=tcp", "p=udp", "p=other"]
    g, gn = group_onehot(back, names, {"p": ["p=tcp", "p=udp", "p=other"]})
    assert gn == ["a", "b", "p"] and np.allclose(g[:, 2], back[:, 2:].sum(axis=1)) and np.allclose(g.sum(1), back.sum(1))


def test_jaccard_and_sparsity():
    a = np.array([[5.0, 4, 0, 0, 1]])
    assert topk_jaccard(a, a, 2) == 1.0 and topk_jaccard(a, np.array([[0, 0, 5.0, 4, 1]]), 2) == 0.0
    assert sparsity(np.array([[8.0, 1, 1]]), 0.8) == 1 and sparsity(np.array([[1.0, 1, 1, 1, 1]]), 0.8) == 4


def test_fidelity_on_a_linear_model():
    """For f = sigmoid(w·x) with exact attributions, deleting top features lowers the class probability."""
    w = np.array([3.0, 0.5, 0.0, -2.0])
    f = lambda X: 1 / (1 + np.exp(-(X @ w)))  # noqa: E731
    rng = np.random.default_rng(2)
    X, base = rng.normal(size=(200, 4)), np.zeros(4)
    phi = X * w
    d_good, i_good = deletion_insertion(f, X, phi, base)
    d_rand, i_rand = deletion_insertion(f, X, rng.normal(size=phi.shape), base)
    assert d_good < d_rand and i_good > i_rand
    comp, suff = comp_suff(f, X, phi, base, 1)
    assert comp > 0 and suff < comp
