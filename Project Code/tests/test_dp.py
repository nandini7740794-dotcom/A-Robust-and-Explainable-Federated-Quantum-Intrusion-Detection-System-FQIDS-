"""Tests for DP-SGD (I11 step 7.1)."""
import math

import numpy as np
import torch

from fqids.models.qnn import QNN
from fqids.privacy.dp import clip_rows, dp_step, init_clip, per_sample_grads, poisson_batch


def setup(n=12, k=4, seed=0):
    """A small QNN and data."""
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(rng.uniform(0, np.pi, (n, k)))
    y = torch.from_numpy((rng.random(n) > 0.5).astype(float))
    return QNN(k, rng=np.random.default_rng(seed)), X, y


def loop_grads(model, X, y):
    """Reference per-sample gradients of [w, a, c] by a loop."""
    out = []
    for i in range(len(X)):
        model.zero_grad()
        torch.nn.functional.binary_cross_entropy(model(X[i:i + 1]), y[i:i + 1], reduction="sum").backward()
        out.append(torch.cat([model.w.grad.reshape(-1), model.a.grad.reshape(1), model.c.grad.reshape(1)]))
    return torch.stack(out)


def test_per_sample_grads_match_loop():
    """Broadcast per-sample gradients (including a and c) equal a loop to 1e-10."""
    model, X, y = setup()
    assert torch.allclose(per_sample_grads(model, X, y), loop_grads(model, X, y), atol=1e-10, rtol=0)


def test_clipped_norms_bounded():
    """Every clipped per-sample norm is ≤ C + 1e-9; rows already below C are unchanged."""
    model, X, y = setup()
    g = per_sample_grads(model, X, y)
    C = float(g.norm(dim=1).median())
    clipped = clip_rows(g, C)
    assert torch.all(clipped.norm(dim=1) <= C + 1e-9)
    small = g.norm(dim=1) <= C
    assert torch.allclose(clipped[small], g[small])
    assert math.isclose(init_clip(model, X, y), C)


def test_no_noise_no_clip_equals_mean():
    """σ = 0, C = ∞: the applied gradient equals (sum of per-sample gradients) / batch."""
    model, X, y = setup()
    ref = loop_grads(model, X, y).sum(dim=0) / 8
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    flat = dp_step(model, X, y, C=math.inf, sigma=0.0, n_client=30, batch=8, optimizer=opt,
                   rng=np.random.default_rng(0))
    got = torch.cat([model.w.grad.reshape(-1), model.a.grad.reshape(1), model.c.grad.reshape(1)])
    assert torch.allclose(flat, ref, atol=1e-10, rtol=0) and torch.allclose(got, ref, atol=1e-10, rtol=0)


def test_noise_scale():
    """With σ > 0 the added noise has standard deviation σ·C / batch."""
    model, X, y = setup()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    C, sigma, batch = 0.5, 2.0, 8
    base = dp_step(model, X, y, C, 0.0, 30, batch, opt, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    noise = torch.stack([dp_step(model, X, y, C, sigma, 30, batch, opt, rng) - base for _ in range(200)])
    assert abs(noise.std().item() - sigma * C / batch) < 0.1 * sigma * C / batch


def test_poisson_batch_and_empty():
    """Poisson batches average q·n rows; an empty batch still applies (noise-only) a step."""
    rng = np.random.default_rng(0)
    sizes = [len(poisson_batch(1000, 0.064, rng)) for _ in range(500)]
    assert abs(np.mean(sizes) - 64) < 2
    model, X, y = setup()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    flat = dp_step(model, X[:0], y[:0], 1.0, 1.0, 30, 8, opt, np.random.default_rng(0))
    assert torch.isfinite(flat).all() and flat.abs().sum() > 0


def test_mlp_vmap_per_sample_grads_match_loop():
    """vmap per-sample gradients of the matched MLP equal one backward pass per row (weighted)."""
    from fqids.models.mlp import MatchedMLP
    rng = np.random.default_rng(3)
    m = MatchedMLP(16, 98, rng)
    x = torch.from_numpy(rng.normal(size=(6, 16)))
    y = torch.from_numpy(rng.integers(0, 2, 6).astype(float))
    w = rng.uniform(0.5, 2.0, 6)
    g = per_sample_grads(m, x, y, w)
    assert g.shape == (6, m.n_params())
    for i in range(6):
        m.zero_grad()
        loss = w[i] * torch.nn.functional.binary_cross_entropy(m(x[i:i + 1]), y[i:i + 1])
        loss.backward()
        ref = torch.cat([p.grad.reshape(-1) for p in m.parameters()])
        assert torch.allclose(g[i], ref, atol=1e-12)


def test_dp_step_updates_mlp():
    """dp_step works on the MLP: all parameters move, and without noise/clipping it equals the mean gradient step."""
    from fqids.models.mlp import MatchedMLP
    rng = np.random.default_rng(4)
    m = MatchedMLP(16, 98, rng)
    x = torch.from_numpy(rng.normal(size=(8, 16)))
    y = torch.from_numpy(rng.integers(0, 2, 8).astype(float))
    before = [p.detach().clone() for p in m.parameters()]
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    flat = dp_step(m, x, y, float("inf"), 0.0, 8, 8, opt, rng)
    mean = per_sample_grads(m.__class__(16, 98, np.random.default_rng(4)), x, y).mean(dim=0)
    assert torch.allclose(flat, mean, atol=1e-12)
    assert all(not torch.equal(a, b.detach()) for a, b in zip(before, m.parameters()))
