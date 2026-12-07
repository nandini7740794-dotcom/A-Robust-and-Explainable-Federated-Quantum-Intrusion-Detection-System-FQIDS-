"""Tests for the QNN (I11 step 5.1)."""
import numpy as np
import pytest
import torch

from fqids.models.qnn import QNN


def inputs(n, k, seed=0):
    """Random inputs in [0, π]."""
    return torch.from_numpy(np.random.default_rng(seed).uniform(0, np.pi, size=(n, k)))


def test_param_counts():
    """k = 16 → 98 parameters; k = 17 → 122 (also equal to the module's real parameter count)."""
    for k, n in ((16, 98), (17, 122)):
        m = QNN(k, rng=np.random.default_rng(0))
        assert m.n_params() == n
        assert sum(p.numel() for p in m.parameters()) == n


def test_output_range():
    """Outputs lie strictly in (0, 1), one per row."""
    m = QNN(16, rng=np.random.default_rng(0))
    p = m(inputs(20, 16))
    assert p.shape == (20,)
    assert torch.all(p > 0) and torch.all(p < 1)


def test_broadcast_grads_equal_loop():
    """Per-sample gradients via w_override broadcasting equal a per-sample loop to 1e-10."""
    m = QNN(16, rng=np.random.default_rng(1))
    x, y = inputs(8, 16, seed=1), torch.tensor([0, 1, 1, 0, 1, 0, 0, 1], dtype=torch.float64)
    bce = torch.nn.functional.binary_cross_entropy
    wb = m.w.detach().unsqueeze(0).repeat(len(x), 1, 1, 1, 1).requires_grad_()
    bce(m(x, w_override=wb), y, reduction="sum").backward()
    for i in range(len(x)):
        m.zero_grad()
        bce(m(x[i:i + 1]), y[i:i + 1], reduction="sum").backward()
        assert torch.allclose(wb.grad[i], m.w.grad, atol=1e-10, rtol=0)


def test_qubit_equals_mixed():
    """default.qubit and default.mixed give the same output to within 1e-8."""
    a = QNN(16, rng=np.random.default_rng(2))
    b = QNN(16, device="default.mixed", rng=np.random.default_rng(2))
    x = inputs(10, 16, seed=2)
    assert torch.max(torch.abs(a(x) - b(x))) < 1e-8


def test_padding_and_depth():
    """k = 17 pads to 20 inputs (5 blocks); depth is reported and grows with blocks."""
    m17 = QNN(17, rng=np.random.default_rng(0))
    assert m17.n_blocks == 5 and m17.pad(inputs(2, 17)).shape == (2, 20)
    assert m17(inputs(2, 17)).shape == (2,)
    d16, d17 = QNN(16).depth(), m17.depth()
    assert isinstance(d16, int) and 0 < d16 < d17


def test_default_dtype_restored():
    """Running the QNN leaves torch's global default dtype unchanged."""
    before = torch.get_default_dtype()
    QNN(16, rng=np.random.default_rng(0))(inputs(2, 16))
    assert torch.get_default_dtype() == before


def test_noisy_mixed_qnn():
    """Depolarizing noise on default.mixed changes the output, shrinks |⟨Z⟩|, and per-sample DP gradients still match a loop."""
    import pytest
    from fqids.privacy.dp import per_sample_grads
    x = torch.from_numpy(np.random.default_rng(1).uniform(0, 3, size=(3, 8)))
    clean = QNN(8, device="default.mixed", rng=np.random.default_rng(0))
    noisy = QNN(8, device="default.mixed", rng=np.random.default_rng(0), noise_p=0.01)
    e0, e1 = clean.expval(x).detach(), noisy.expval(x).detach()
    assert not torch.allclose(e0, e1) and bool((e1.abs() < e0.abs()).all())
    y = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    g = per_sample_grads(noisy, x, y)
    for i in range(3):
        noisy.zero_grad()
        torch.nn.functional.binary_cross_entropy(noisy(x[i:i + 1]), y[i:i + 1]).backward()
        ref = torch.cat([noisy.w.grad.reshape(-1), noisy.a.grad.reshape(-1), noisy.c.grad.reshape(-1)])
        assert torch.allclose(g[i], ref, atol=1e-10)
    with pytest.raises(ValueError):
        QNN(8, noise_p=0.01)


@pytest.mark.parametrize("k,params", [(30, 194), (16, 98)])
def test_protocol_parameter_count(k, params):
    """Manuscript Table 2: P = 24B + 2 → 194 (UNSW-NB15, k = 30, B = 8) and 98 (CICIDS2017, k = 16, B = 4)."""
    m = QNN(k, rng=np.random.default_rng(0))
    assert m.n_params() == params == sum(p.numel() for p in m.parameters())
