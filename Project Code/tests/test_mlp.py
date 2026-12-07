"""Tests for the parameter-matched MLP search (I11 step 5.2)."""
import logging

import pytest

from fqids.models.mlp import matched_mlp, mlp_param_count


def test_param_count_formula():
    """16→4→5→1 has 99 parameters; 16→5→1 has 91."""
    assert mlp_param_count(16, (4, 5)) == 99
    assert mlp_param_count(16, (5,)) == 91


@pytest.mark.parametrize("k,target", [(16, 98), (17, 122)])
def test_within_tolerance(k, target):
    """The chosen architecture is within 5% of the target, and its count is correct."""
    best = matched_mlp(k, target)
    assert best["rel_error"] <= 0.05
    assert best["n_params"] == mlp_param_count(k, best["hidden"])
    assert abs(best["n_params"] - target) / target == best["rel_error"]


def test_k16_needs_two_layers():
    """No one-layer width is within 5% of 98 (91 / 109), so two layers are used (E12)."""
    best = matched_mlp(16, 98)
    assert all(abs(mlp_param_count(16, (h,)) - 98) / 98 > 0.05 for h in range(1, 65))
    assert len(best["hidden"]) == 2 and best["rel_error"] <= 0.05


def test_one_layer_preferred_when_possible():
    """If a one-layer net is within tolerance, it is chosen over a closer two-layer net."""
    best = matched_mlp(16, 91)
    assert best["hidden"] == (5,)


def test_logs_choice(caplog):
    """The chosen architecture is logged."""
    with caplog.at_level(logging.INFO, logger="fqids.models.mlp"):
        matched_mlp(17, 122)
    assert "matched MLP" in caplog.text


def test_protocol_cicids_architecture():
    """Table 10: CICIDS2017 matched MLP is 16-5-2-1 (100 parameters) via architecture_overrides."""
    assert matched_mlp(16, 98)["hidden"] == (5, 2)
    assert matched_mlp(16, 98)["n_params"] == 100


def test_tie_break_avoids_bottleneck():
    """I1 F4: among equal-error candidates the largest minimum width wins (no 1-unit layer)."""
    assert matched_mlp(17, 122)["hidden"] == (4, 8)


def test_matched_mlp_module():
    """MatchedMLP: parameter count equals the matched count, outputs in (0, 1), init reproducible from rng."""
    import numpy as np
    import torch
    from fqids.models.mlp import MatchedMLP
    from fqids.models.qnn import QNN
    for k in (16, 30):
        target = QNN(k, rng=np.random.default_rng(0)).n_params()
        m = MatchedMLP(k, target, np.random.default_rng(0))
        assert m.n_params() == m.match["n_params"] and abs(m.n_params() - target) / target <= 0.05
        p = m(torch.randn(7, k, dtype=torch.float64))
        assert p.shape == (7,) and bool(((p > 0) & (p < 1)).all())
        m2 = MatchedMLP(k, target, np.random.default_rng(0))
        assert all(torch.equal(a, b) for a, b in zip(m.parameters(), m2.parameters()))


def test_matched_mlp_uses_tanh():
    """Hidden layers are tanh (I1 F10): forward equals sigmoid(W2·tanh(W1·x)) computed by hand."""
    import numpy as np
    import torch
    from fqids.models.mlp import MatchedMLP
    m = MatchedMLP(30, 193, np.random.default_rng(0))
    x = torch.randn(5, 30, dtype=torch.float64)
    h = x
    for lin in m.layers[:-1]:
        h = torch.tanh(h @ lin.weight.T + lin.bias)
    ref = torch.sigmoid(h @ m.layers[-1].weight.T + m.layers[-1].bias).squeeze(-1)
    assert torch.allclose(m(x), ref)
