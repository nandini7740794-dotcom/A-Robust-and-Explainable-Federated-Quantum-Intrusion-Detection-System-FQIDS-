"""Patch QGAN oversampling of a client's minority class (I11 step 6.3, S4 §7, S5 §3.3, E8, E13).

Generator: P = ceil(k/q) sub-generators. Each embeds z ~ U[0, 2π]^q with
AngleEmbedding(RY), applies ``qgan.layers`` layers of {``qgan.rotations`` rotation angles per
qubit; CNOT ring} and outputs ⟨Z_i⟩ for every qubit. With q_G = 6, L_G = 3 and one RY angle
this gives 18 parameters per patch: 90 (UNSW-NB15, 5 patches) and 54 (CICIDS2017, 3 patches),
manuscript Table 2 / Table 24. Patches are concatenated, cut to k values and mapped
v → (v + 1)·π/2 (the range of the scaled inputs). Discriminator: MLP k → 32 → 16 → 1
(LeakyReLU, sigmoid). BCE, Adam (lr_g 0.01, lr_d 0.001), ``qgan.iterations`` iterations; each
iteration draws a batch of ``qgan.batch`` minority rows (without replacement when there are
enough rows) and does one discriminator and one generator update (manuscript Section 3.3).
"""
import math

import numpy as np
import pennylane as qml
import torch

from fqids.config import load_defaults
from fqids.models.qnn import ansatz_layer, float64_default
from fqids.resample.classical import minority_info
from fqids.resample.ctgan_gen import n_to_generate


class PatchGenerator(torch.nn.Module):
    """Quantum patch generator mapping latent z (batch, q) to (batch, k) values in [0, π]."""

    def __init__(self, k, q, n_layers, init_std, rng, n_rot=1):
        """P = ceil(k/q) patches, each with weights (n_layers, q, n_rot) ~ N(0, init_std) drawn from rng."""
        super().__init__()
        self.k, self.q, self.n_layers = k, q, n_layers
        self.n_patches = math.ceil(k / q)
        w0 = rng.normal(0.0, init_std, size=(self.n_patches, n_layers, q, n_rot))
        self.w = torch.nn.Parameter(torch.from_numpy(w0))
        dev = qml.device("default.qubit", wires=q)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def patch(z, w):
            """One sub-generator: embed z, ansatz layers, ⟨Z_i⟩ on every qubit."""
            qml.AngleEmbedding(z, wires=range(q), rotation="Y")
            for l in range(n_layers):
                ansatz_layer(w[l], q)
            return [qml.expval(qml.PauliZ(i)) for i in range(q)]

        self.patch = patch

    def forward(self, z):
        """Concatenate the patch outputs, keep k values and map [−1, 1] → [0, π]."""
        with float64_default():
            outs = [torch.stack(self.patch(z, self.w[p]), dim=-1) for p in range(self.n_patches)]
        v = torch.cat(outs, dim=-1)[..., :self.k]
        return (v + 1) * math.pi / 2


def make_discriminator(k, hidden, seed):
    """MLP k → hidden… → 1 with LeakyReLU and a sigmoid output, initialised from ``seed``."""
    layers, width = [], k
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for h in hidden:
            layers += [torch.nn.Linear(width, h, dtype=torch.float64), torch.nn.LeakyReLU()]
            width = h
        layers += [torch.nn.Linear(width, 1, dtype=torch.float64), torch.nn.Sigmoid()]
        return torch.nn.Sequential(*layers)


def latent(n, q, rng):
    """n latent vectors z ~ U[0, 2π]^q."""
    return torch.from_numpy(rng.uniform(0.0, 2 * math.pi, size=(n, q)))


def _step(G, D, opt_g, opt_d, real, rng):
    """One discriminator update then one generator update; returns (loss_d, loss_g)."""
    bce = torch.nn.functional.binary_cross_entropy
    n = len(real)
    ones, zeros = torch.ones(n, 1, dtype=torch.float64), torch.zeros(n, 1, dtype=torch.float64)
    opt_d.zero_grad()
    with torch.no_grad():
        fake = G(latent(n, G.q, rng))
    loss_d = bce(D(real), ones) + bce(D(fake), zeros)
    loss_d.backward()
    opt_d.step()
    opt_g.zero_grad()
    loss_g = bce(D(G(latent(n, G.q, rng))), ones)
    loss_g.backward()
    opt_g.step()
    return loss_d.item(), loss_g.item()


def train_qgan(X_min, rng, cfg=None):
    """Train the patch QGAN on the minority rows ``X_min``; return (generator, per-iteration losses)."""
    d = load_defaults()
    cfg = cfg or d["qgan"]
    X_min = torch.as_tensor(np.asarray(X_min), dtype=torch.float64)
    G = PatchGenerator(X_min.shape[1], cfg["qubits"], cfg["layers"], d["qnn"]["init_std"], rng, cfg["rotations"])
    D = make_discriminator(X_min.shape[1], cfg["disc_hidden"], int(rng.integers(2**31 - 1)))
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"])
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"])
    losses, n, b = [], len(X_min), cfg["batch"]
    for it in range(1, cfg["iterations"] + 1):
        idx = rng.choice(n, size=min(b, n), replace=False)
        ld, lg = _step(G, D, opt_g, opt_d, X_min[idx], rng)
        losses.append({"iteration": it, "loss_d": ld, "loss_g": lg})
    return G, losses


def sample_qgan(G, n, rng):
    """Draw ``n`` synthetic rows (n, k) in [0, π] from a trained generator."""
    with torch.no_grad():
        return G(latent(n, G.q, rng)).numpy()


def _log(ratio, status, n_min, n_maj, n_synth=0, losses=None):
    """Per-client log record (losses per iteration when trained)."""
    return {"strategy": "qgan", "ratio": ratio, "status": status, "n_minority": n_min,
            "n_majority": n_maj, "n_synthetic": n_synth, "losses": losses or []}


def qgan_resample(X, y, ratio, rng):
    """Oversample the client's minority class with the QGAN; returns (X2, y2, generator, log)."""
    d = load_defaults()
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    minority, n_min, n_maj = minority_info(y)
    if n_min == 0:
        return X, y, None, _log(ratio, "no_minority", n_min, n_maj)
    if minority is None:
        return X, y, None, _log(ratio, "equal_classes", n_min, n_maj)
    if n_min / n_maj >= ratio:
        return X, y, None, _log(ratio, "already_balanced", n_min, n_maj)
    if n_min < d["resample"]["min_rows_generator"]:
        return X, y, None, _log(ratio, "too_few", n_min, n_maj)
    G, losses = train_qgan(X[y == minority], rng)
    n = n_to_generate(n_min, n_maj, ratio)
    X2 = np.vstack([X, sample_qgan(G, n, rng)])
    y2 = np.concatenate([y, np.full(n, minority, dtype=y.dtype)])
    return X2, y2, G, _log(ratio, "resampled", n_min, n_maj, n, losses)
