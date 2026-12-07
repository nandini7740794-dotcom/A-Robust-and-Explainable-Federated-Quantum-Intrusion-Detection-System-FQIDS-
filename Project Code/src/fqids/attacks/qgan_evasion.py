"""QGAN evasion attack (I11 Phase 13, S4 §14, E23).

Attacker knowledge (to state in the paper): white-box. The attacker has the trained QNN (weights and readout), the
fitted preprocessing chain and malicious rows from the training distribution; it can backpropagate through the
simulator. It perturbs only numeric features, with ‖δ‖∞ ≤ ε_max in the standardized space.

Generator: conditional quantum patch generator on ``qgan.qubits`` qubits. Patch p embeds the latent z (RY), then
q of the row's own PCA angles (RZ; components p·q … p·q+q−1, cycled) as the condition, then ``qgan.layers``
RY-RZ + CNOT-ring layers, and reads ⟨Z_i⟩ on every qubit. Patches are concatenated and cut to the numeric
columns: δ = ε_max · ⟨Z⟩ ∈ [−ε_max, ε_max]. Training: Adam (``qgan.lr_g``), ``qgan.epochs`` epochs in batches of
``qgan.batch``, loss = −log(1 − P_attack(s + δ)) (push malicious rows to benign). The target QNN is fixed.
"""
import math

import numpy as np
import pennylane as qml
import torch

from fqids.models.qnn import ansatz_layer, float64_default


class EvasionGenerator(torch.nn.Module):
    """Conditional quantum patch generator: (latent z, row angles x) → bounded perturbation δ."""

    def __init__(self, n_out, k, q, n_layers, init_std, eps_max, rng):
        """``n_out`` numeric columns to perturb; ``k`` conditioning angles per row."""
        super().__init__()
        self.n_out, self.k, self.q, self.eps_max = n_out, k, q, float(eps_max)
        self.n_patches = math.ceil(n_out / q)
        self.w = torch.nn.Parameter(torch.from_numpy(rng.normal(0.0, init_std, size=(self.n_patches, n_layers, q, 2))))
        self.cond_idx = [[(p * q + i) % k for i in range(q)] for p in range(self.n_patches)]
        dev = qml.device("default.qubit", wires=q)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def patch(z, c, w):
            qml.AngleEmbedding(z, wires=range(q), rotation="Y")
            qml.AngleEmbedding(c, wires=range(q), rotation="Z")
            for l in range(n_layers):
                ansatz_layer(w[l], q)
            return [qml.expval(qml.PauliZ(i)) for i in range(q)]

        self.patch = patch

    def forward(self, z, x_angles):
        """δ of shape (batch, n_out), every entry in [−eps_max, eps_max]."""
        with float64_default():
            outs = [torch.stack(self.patch(z, x_angles[:, idx], self.w[p]), dim=-1)
                    for p, idx in enumerate(self.cond_idx)]
        return self.eps_max * torch.cat(outs, dim=-1)[:, :self.n_out]


def latent(n, q, rng):
    """z ~ U[0, 2π]^q."""
    return torch.from_numpy(rng.uniform(0.0, 2 * math.pi, size=(n, q)))


def full_delta(G, ct, s, rng):
    """Generator δ padded to all standardized columns (one-hot columns get 0)."""
    s = torch.as_tensor(s, dtype=torch.float64)
    d = G(latent(len(s), G.q, rng), ct.angles(s))
    pad = torch.zeros(len(s), s.shape[1] - d.shape[1], dtype=torch.float64)
    return torch.cat([d, pad], dim=1)


def train_evasion(model, ct, s_mal, cfg_qgan, init_std, eps_max, rng):
    """Train the generator against the fixed ``model`` on malicious standardized rows; return (G, per-epoch loss)."""
    s_mal = torch.as_tensor(np.asarray(s_mal), dtype=torch.float64)
    G = EvasionGenerator(ct.n_numeric, ct.components.shape[0], cfg_qgan["qubits"], cfg_qgan["layers"], init_std,
                         eps_max, rng)
    for p in model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(G.parameters(), lr=cfg_qgan["lr_g"])
    hist = []
    for epoch in range(1, cfg_qgan["epochs"] + 1):
        order, losses = rng.permutation(len(s_mal)), []
        for b in range(0, len(s_mal), cfg_qgan["batch"]):
            s = s_mal[order[b:b + cfg_qgan["batch"]]]
            p = torch.clamp(model(ct.angles(s + full_delta(G, ct, s, rng))), 1e-12, 1 - 1e-12)
            loss = -torch.log(1 - p).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        hist.append({"epoch": epoch, "loss": float(np.mean(losses))})
    return G, hist


def generate(G, ct, s, rng):
    """Adversarial standardized rows s + δ (numpy); asserts the norm bound."""
    with torch.no_grad():
        d = full_delta(G, ct, s, rng)
    assert float(d.abs().max()) <= G.eps_max + 1e-12
    return (torch.as_tensor(s, dtype=torch.float64) + d).numpy()
