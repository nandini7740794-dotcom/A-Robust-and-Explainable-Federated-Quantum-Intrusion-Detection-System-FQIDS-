"""Centralized training loop (I11 step 5.3, S4 §8).

Adam, (weighted) binary cross-entropy, shuffling with an explicit rng each epoch,
early stopping on the validation loss. The model maps x to P(attack) in (0, 1).
"""
import copy

import numpy as np
import torch


def _t(a):
    """As a float64 torch tensor."""
    return torch.as_tensor(np.asarray(a), dtype=torch.float64)


def bce(p, y, weight=None):
    """Mean binary cross-entropy; with ``weight``, the mean of weight·loss per row."""
    return torch.nn.functional.binary_cross_entropy(p, y, weight=weight)


def _epoch(model, opt, X, y, w, batch, rng):
    """One shuffled pass over the training data; returns the mean batch loss."""
    order = rng.permutation(len(X))
    losses = []
    for start in range(0, len(X), batch):
        b = order[start:start + batch]
        opt.zero_grad()
        loss = bce(model(X[b]), y[b], None if w is None else w[b])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def evaluate_loss(model, X, y):
    """Unweighted BCE of ``model`` on (X, y) without gradients."""
    with torch.no_grad():
        return bce(model(_t(X)), _t(y)).item()


def train_centralized(model, X, y, Xv, yv, lr, batch, max_epochs, patience,
                      sample_weight=None, rng=None):
    """Train with Adam and early stopping on val loss.

    Returns ``(best_state_dict, history)``; the model is left holding the best weights.
    ``history`` is a list of {epoch, train_loss, val_loss}. ``rng`` (np.random.Generator)
    is required for shuffling.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) is required")
    X, y = _t(X), _t(y)
    w = None if sample_weight is None else _t(sample_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, since_best, history = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        train_loss = _epoch(model, opt, X, y, w, batch, rng)
        val_loss = evaluate_loss(model, Xv, yv)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_state, since_best = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    model.load_state_dict(best_state)
    return best_state, history
