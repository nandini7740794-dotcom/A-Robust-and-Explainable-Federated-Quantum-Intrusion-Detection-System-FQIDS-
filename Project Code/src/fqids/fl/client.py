"""Federated client (I11 step 8.1, S4 §9–10, R3.5, E3).

``prepare`` runs once: the imbalance strategy is applied to the client's local rows only,
recording n_real (before augmentation, used by FedAvg) and n_aug. ``train`` loads the
global state first, builds a fresh Adam, runs E local epochs (DP-SGD steps when DP is on)
and returns the float32 update local − global. ``prox_mu`` > 0 adds the FedProx proximal term
(μ/2)·‖w − w_global‖² to every local step (Li et al. 2020; manuscript Section 4.3, FedProx-MLP).
"""
import math
import time

import numpy as np
import torch

from fqids.privacy.dp import dp_step, init_clip, poisson_batch
from fqids.resample.classical import resample
from fqids.resample.ctgan_gen import ctgan_resample
from fqids.resample.qgan import qgan_resample
from fqids.train import bce


def flat_params(model):
    """All parameters in ``model.parameters()`` order as one float64 numpy vector."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy().copy()


def load_flat(model, vec):
    """Write a flat vector into the model's parameters (inverse of ``flat_params``)."""
    start = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.as_tensor(vec[start:start + n], dtype=p.dtype).reshape(p.shape))
            start += n


class Client:
    """One federated client holding its local (PCA-space) training rows and a model copy."""

    def __init__(self, cid, X, y, model):
        """``X``/``y``: the client's local rows; ``model``: its own model instance."""
        self.cid, self.model = cid, model
        self.X, self.y = np.asarray(X, dtype=float), np.asarray(y)
        self.weight, self.prep_log, self.dp_steps = None, None, 0

    def prepare(self, strategy, ratio, rng):
        """Apply the imbalance strategy to the local rows once; store n_real, n_aug and the log."""
        t0 = time.perf_counter()
        self.n_real = len(self.y)
        if strategy == "ctgan":
            X2, y2, w, log = ctgan_resample(self.X, self.y, ratio, rng)
        elif strategy == "qgan":
            X2, y2, self.generator, log = qgan_resample(self.X, self.y, ratio, rng)  # 3rd value: generator, not weights
            w = None
        else:
            X2, y2, w, log = resample(self.X, self.y, strategy, ratio, rng)
        self.X, self.y, self.weight = np.asarray(X2, dtype=float), np.asarray(y2), w
        self.n_aug = len(self.y)
        self.prep_log = {**log, "time_s": time.perf_counter() - t0}
        return self.prep_log

    def clip_bound(self, global_state):
        """Median per-sample gradient norm on the augmented data at the global state (E2)."""
        self.model.load_state_dict(global_state)
        return init_clip(self.model, torch.from_numpy(self.X), torch.from_numpy(self.y.astype(float)),
                         self.weight)

    def _plain_epoch(self, opt, batch, rng, prox=None):
        """One shuffled pass with (weighted) BCE; ``prox`` = (μ, global parameter tensors) adds the FedProx term."""
        X, y = torch.from_numpy(self.X), torch.from_numpy(self.y.astype(float))
        w = None if self.weight is None else torch.from_numpy(self.weight)
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            b = order[s:s + batch]
            opt.zero_grad()
            loss = bce(self.model(X[b]), y[b], None if w is None else w[b])
            if prox is not None:
                mu, ref = prox
                loss = loss + 0.5 * mu * sum(((p - r) ** 2).sum() for p, r in zip(self.model.parameters(), ref))
            loss.backward()
            opt.step()

    def _dp_epoch(self, opt, batch, dp, rng):
        """⌈1/q⌉ Poisson-sampled DP-SGD steps (q = batch / n_aug)."""
        q = batch / self.n_aug
        X, y = torch.from_numpy(self.X), torch.from_numpy(self.y.astype(float))
        for _ in range(math.ceil(1 / q)):
            b = poisson_batch(self.n_aug, q, rng)
            wb = None if self.weight is None else self.weight[b]
            dp_step(self.model, X[b], y[b], dp["C"], dp["sigma"], self.n_aug, batch, opt, rng, wb)
            self.dp_steps += 1

    def train(self, global_state, epochs, lr, batch, dp, rng, prox_mu=0.0):
        """Load the global state, train E epochs with a fresh Adam; return float32 (local − global)."""
        self.model.load_state_dict(global_state)
        start = flat_params(self.model)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        if prox_mu and dp is not None:
            raise ValueError("FedProx (prox_mu > 0) is implemented without DP only")
        prox = (prox_mu, [p.detach().clone() for p in self.model.parameters()]) if prox_mu else None
        for _ in range(epochs):
            if dp is None:
                self._plain_epoch(opt, batch, rng, prox)
            else:
                self._dp_epoch(opt, batch, dp, rng)
        return (flat_params(self.model) - start).astype(np.float32)
