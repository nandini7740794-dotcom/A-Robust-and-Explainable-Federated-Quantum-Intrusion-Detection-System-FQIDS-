"""Record-level DP-SGD for the QNN on one client (I11 step 7.1, S4 §10, E2, E27).

Per-sample gradients come from parameter broadcasting (E27): the circuit weights and
the readout scale a and bias c are replicated once per row, so the gradient of the
summed loss w.r.t. the replicas is the per-sample gradient. Each is clipped to norm C,
summed, N(0, σ²C²) noise is added, and the result is divided by the expected batch size
q·n_client (= ``batch``). Batches are Poisson-sampled (each row with probability q).
"""
import numpy as np
import torch


def per_sample_grads(model, xb, yb, weight=None):
    """(n, P) per-sample gradients of the (weighted) BCE w.r.t. ``model.parameters()`` in order.

    QNN ([w, a, c]): parameter broadcasting (E27). Any other module (the matched MLP):
    ``torch.func.vmap`` over ``torch.func.grad`` of the single-row loss.
    """
    if hasattr(model, "expval"):
        return _qnn_per_sample_grads(model, xb, yb, weight)
    names = [n for n, _ in model.named_parameters()]
    params = {n: p.detach() for n, p in model.named_parameters()}
    x = torch.as_tensor(xb, dtype=torch.float64)
    y = torch.as_tensor(yb, dtype=torch.float64)
    w = torch.ones(len(x), dtype=torch.float64) if weight is None else torch.as_tensor(weight, dtype=torch.float64)

    def row_loss(p, xi, yi, wi):
        prob = torch.func.functional_call(model, p, (xi.unsqueeze(0),))
        return wi * torch.nn.functional.binary_cross_entropy(prob, yi.unsqueeze(0), reduction="sum")

    g = torch.func.vmap(torch.func.grad(row_loss), in_dims=(None, 0, 0, 0))(params, x, y, w)
    return torch.cat([g[n].reshape(len(x), -1) for n in names], dim=1)


def _qnn_per_sample_grads(model, xb, yb, weight=None):
    """QNN per-sample gradients by broadcasting the weights, a and c once per row."""
    n = len(xb)
    wb = model.w.detach().unsqueeze(0).repeat(n, *([1] * model.w.dim())).requires_grad_()
    ab = model.a.detach().repeat(n).requires_grad_()
    cb = model.c.detach().repeat(n).requires_grad_()
    p = torch.sigmoid(ab * model.expval(xb, w_override=wb) + cb)
    y = torch.as_tensor(yb, dtype=torch.float64)
    loss = torch.nn.functional.binary_cross_entropy(p, y, reduction="none")
    if weight is not None:
        loss = loss * torch.as_tensor(weight, dtype=torch.float64)
    loss.sum().backward()
    return torch.cat([wb.grad.reshape(n, -1), ab.grad.unsqueeze(1), cb.grad.unsqueeze(1)], dim=1)


def clip_rows(grads, C):
    """Scale every row to norm at most C (C = inf leaves rows unchanged)."""
    norms = grads.norm(dim=1, keepdim=True)
    factor = torch.clamp(C / torch.clamp(norms, min=1e-300), max=1.0)
    return grads * factor


def init_clip(model, X, y, weight=None):
    """C = median per-sample gradient norm over the client's (augmented) data (E2)."""
    return float(per_sample_grads(model, X, y, weight).norm(dim=1).median())


def poisson_batch(n_client, q, rng):
    """Indices of a Poisson batch: each row included independently with probability q."""
    return np.flatnonzero(rng.random(n_client) < q)


def _set_grads(model, flat):
    """Write a flat gradient vector into the .grad of ``model.parameters()`` in order."""
    params = list(model.parameters())
    for param, chunk in zip(params, torch.split(flat, [p.numel() for p in params])):
        param.grad = chunk.reshape(param.shape).clone()


def dp_step(model, xb, yb, C, sigma, n_client, batch, optimizer, rng, weight=None):
    """One DP-SGD step: per-sample grads → clip to C → sum + N(0, σ²C²) → / batch → optimizer.step().

    ``n_client`` is the augmented client size (q = batch / n_client); ``rng`` draws the noise.
    Returns the noisy averaged gradient that was applied.
    """
    n_params = sum(p.numel() for p in model.parameters())
    if len(xb) > 0:
        total = clip_rows(per_sample_grads(model, xb, yb, weight), C).sum(dim=0)
    else:
        total = torch.zeros(n_params, dtype=torch.float64)
    if sigma > 0:
        total = total + torch.from_numpy(rng.normal(0.0, sigma * C, size=n_params))
    flat = total / batch
    optimizer.zero_grad()
    _set_grads(model, flat)
    optimizer.step()
    return flat
