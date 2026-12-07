"""Parameter-matched MLP architecture search (I11 step 5.2, S4 §8 fairness control, E12).

Search 1 hidden layer (k→h→1, h ≤ max_hidden) first; only if none is within the
tolerance, search 2 hidden layers (k→h1→h2→1, h1, h2 ≤ max_hidden). Among the
candidates within ±tolerance the smallest relative error wins; ties go to the
largest minimum hidden width (no bottleneck, I1 F4), then fewer parameters.
"""
import logging
import math

import torch

from fqids.config import load_defaults

log = logging.getLogger(__name__)


def mlp_param_count(k, hidden):
    """Weights + biases of a dense k → hidden[0] → … → 1 network."""
    sizes = [k, *hidden, 1]
    return sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:]))


def _best(k, target, candidates, tol):
    """Return the best candidate within tolerance as a dict, or None."""
    scored = []
    for hidden in candidates:
        n = mlp_param_count(k, hidden)
        err = abs(n - target) / target
        if err <= tol:
            scored.append((err, -min(hidden), n, hidden))
    if not scored:
        return None
    err, _, n, hidden = min(scored)
    return {"hidden": hidden, "n_params": n, "target": target, "rel_error": err}


def matched_mlp(k, target, cfg=None):
    """Return {hidden, n_params, target, rel_error} for the MLP closest to ``target`` parameters."""
    cfg = cfg or load_defaults()["mlp_match"]
    tol, h_max = cfg["tolerance"], cfg["max_hidden"]
    for o in cfg.get("architecture_overrides", []):
        if o["k"] == k and o["target"] == target:
            hidden = tuple(o["hidden"])
            n = mlp_param_count(k, hidden)
            err = abs(n - target) / target
            if err <= tol:
                best = {"hidden": hidden, "n_params": n, "target": target, "rel_error": err}
                log.info("matched MLP for k=%d target=%d: %s (manuscript override)", k, target, best)
                return best
            raise ValueError(
                f"manuscript architecture override {hidden} for k={k} target={target} "
                f"has {n} params ({err:.1%} error), outside tolerance {tol:.0%}"
            )
    widths = range(1, h_max + 1)
    best = _best(k, target, [(h,) for h in widths], tol)
    if best is None and cfg["allow_two_layers"]:
        best = _best(k, target, [(a, b) for a in widths for b in widths], tol)
    if best is None:
        raise ValueError(f"no MLP within {tol:.0%} of {target} parameters for k={k}")
    log.info("matched MLP for k=%d target=%d: %s", k, target, best)
    return best


class MatchedMLP(torch.nn.Module):
    """Parameter-matched MLP for the R3.1 fairness ablation (I11 Phase 10 block 3, I1 F10).

    k → hidden (tanh) → 1 (sigmoid), float64, widths from ``matched_mlp(k, target)``.
    Weights and biases ~ U(−1/√fan_in, 1/√fan_in) (torch's default bound for Linear),
    drawn from ``rng`` (np.random.Generator) so the init does not use a global RNG.
    tanh, not ReLU (I1 F10, changed 2026-11-18): with 4–6 hidden units most ReLU units died
    (3 of 4 in some seeds), so the working parameter count fell below the matched count.
    """

    def __init__(self, k, target, rng):
        """Build the network matched to ``target`` trainable parameters."""
        super().__init__()
        self.match = matched_mlp(k, target)
        sizes = [k, *self.match["hidden"], 1]
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b, dtype=torch.float64) for a, b in zip(sizes[:-1], sizes[1:]))
        with torch.no_grad():
            for lin in self.layers:
                bound = 1.0 / math.sqrt(lin.in_features)
                lin.weight.copy_(torch.from_numpy(rng.uniform(-bound, bound, size=tuple(lin.weight.shape))))
                lin.bias.copy_(torch.from_numpy(rng.uniform(-bound, bound, size=tuple(lin.bias.shape))))

    def forward(self, x):
        """P(attack) for x of shape (n, k)."""
        h = torch.as_tensor(x, dtype=torch.float64)
        for lin in self.layers[:-1]:
            h = torch.tanh(lin(h))
        return torch.sigmoid(self.layers[-1](h)).squeeze(-1)

    def n_params(self):
        """Trainable parameter count."""
        return sum(p.numel() for p in self.parameters())

    def depth(self):
        """Number of dense layers."""
        return len(self.layers)


class SinusoidalMLP(MatchedMLP):
    """Control of manuscript Section 4.3 / Table 10: the matched MLP fed sin(x) and cos(x) of every scaled component
    (x ∈ [0, π], the QNN's rotation angle), mimicking the periodic encoding of the circuit. The hidden widths are
    re-matched for the 2k inputs so that the parameter count stays within the tolerance of the QNN's P."""

    def __init__(self, k, target, rng):
        """Build on 2k inputs, matched to ``target`` parameters."""
        super().__init__(2 * k, target, rng)

    def forward(self, x):
        """P(attack) for x of shape (n, k)."""
        x = torch.as_tensor(x, dtype=torch.float64)
        return super().forward(torch.cat([torch.sin(x), torch.cos(x)], dim=-1))


class BoundedOutputMLP(MatchedMLP):
    """Control of manuscript Section 4.3 / Table 10: the matched MLP with a bounded output, p = σ(a·tanh(z) + b),
    where z is the last unit; a and b are trainable (+2 parameters: 195 / 102), mimicking the bounded expectation
    value ⟨Z⟩ ∈ [−1, 1] with trainable scale and bias of the QNN readout (Eq. 8)."""

    def __init__(self, k, target, rng):
        """The matched MLP plus a trainable output scale (init 1) and bias (init 0)."""
        super().__init__(k, target, rng)
        self.scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
        self.shift = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def forward(self, x):
        """P(attack) for x of shape (n, k)."""
        h = torch.as_tensor(x, dtype=torch.float64)
        for lin in self.layers[:-1]:
            h = torch.tanh(lin(h))
        z = self.layers[-1](h).squeeze(-1)
        return torch.sigmoid(self.scale * torch.tanh(z) + self.shift)
