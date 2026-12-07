"""QGAN-based IDS baseline [6] (Cirillo & Esposito, ICAART/QAIO 2025), re-implemented from the paper and the
authors' notebook (github.com/francocirill/qgan, QGAN.ipynb). Spec and sources: I15 §[6].

Generator (n = number of features = qubits): H on every qubit → ZZFeatureMap(n, entanglement="full", reps=2) whose
angles are trainable (in the notebook every circuit parameter except the noise inputs is a weight) → EfficientSU2(n,
reps=9; RY-RZ rotation layers, reverse-linear CX entanglement, final rotation layer) → RX(z_i) noise on qubit i,
z ~ N(0, 1). Interpret function: feature i = marginal probability of qubit i (the notebook sums the |…0_i…⟩ outcomes,
i.e. P(qubit i = 0); the paper writes P(qubit i = 1); the two are equivalent up to relabelling, we follow the code).
Weights initialised U[0, 1) (``algorithm_globals.random.random``). Analytic probabilities (the notebook samples 10,000
shots; noted as a deviation).
Discriminator: Linear(n, 128) → LeakyReLU(0.2) → Linear(128, 1) → sigmoid.
Training on benign rows only: per batch, D on real (label 1), D on G(z) (label 0), one D step; then one G step with
label 1. BCE; Adam lr 0.01 / 0.01, betas (0.7, 0.999), weight decay 0.005; 80 epochs; batch 64.
Detection: a row is benign if D(x) > τ; attack score = 1 − D(x).
"""
import numpy as np
import pennylane as qml
import torch

from fqids.models.qnn import float64_default

REPS_ZZ, REPS_SU2 = 2, 9


def _zz_feature_map(x, n):
    """Qiskit ZZFeatureMap(n, reps=2, entanglement='full'): per rep, H; P(2x_i); for i<j: CX, P(2(π−x_i)(π−x_j)), CX."""
    for _ in range(REPS_ZZ):
        for i in range(n):
            qml.Hadamard(wires=i)
            qml.PhaseShift(2.0 * x[..., i], wires=i)
        for i in range(n):
            for j in range(i + 1, n):
                qml.CNOT(wires=[i, j])
                qml.PhaseShift(2.0 * (np.pi - x[..., i]) * (np.pi - x[..., j]), wires=j)
                qml.CNOT(wires=[i, j])


def _efficient_su2(w, n):
    """Qiskit EfficientSU2(n, reps=9): (RY, RZ) layer, reverse-linear CX, repeated; final (RY, RZ) layer."""
    for r in range(REPS_SU2 + 1):
        for i in range(n):
            qml.RY(w[r, 0, i], wires=i)
            qml.RZ(w[r, 1, i], wires=i)
        if r < REPS_SU2:
            for i in reversed(range(n - 1)):
                qml.CNOT(wires=[i, i + 1])


class QGANGenerator(torch.nn.Module):
    """Quantum generator: noise z (batch, n) → n marginal probabilities in [0, 1]."""

    def __init__(self, n, rng):
        super().__init__()
        self.n = n
        self.zz = torch.nn.Parameter(torch.from_numpy(rng.random(n)))
        self.su2 = torch.nn.Parameter(torch.from_numpy(rng.random((REPS_SU2 + 1, 2, n))))
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circ(z, zz, su2):
            for i in range(n):
                qml.Hadamard(wires=i)
            _zz_feature_map(zz, n)
            _efficient_su2(su2, n)
            for i in range(n):
                qml.RX(z[..., i], wires=i)
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]

        self.circ = circ

    def forward(self, z):
        """P(qubit i = 0) = (1 + ⟨Z_i⟩) / 2 for every qubit."""
        with float64_default():
            ev = torch.stack(self.circ(z, self.zz, self.su2), dim=-1)
        return (1.0 + ev) / 2.0

    def n_params(self):
        return self.zz.numel() + self.su2.numel()


def make_discriminator(n, seed):
    """Linear(n, 128) → LeakyReLU(0.2) → Linear(128, 1) → sigmoid (float64), initialised from ``seed``."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return torch.nn.Sequential(torch.nn.Linear(n, 128, dtype=torch.float64), torch.nn.LeakyReLU(0.2),
                                   torch.nn.Linear(128, 1, dtype=torch.float64), torch.nn.Sigmoid())


def train_qgan_ids(X_benign, rng, epochs=80, batch=64, lr_g=0.01, lr_d=0.01, betas=(0.7, 0.999), wd=0.005):
    """Train G and D on benign rows (values in [0, 1]); return (G, D, per-epoch losses)."""
    X = torch.as_tensor(np.asarray(X_benign), dtype=torch.float64)
    n = X.shape[1]
    G, D = QGANGenerator(n, rng), make_discriminator(n, int(rng.integers(2**31 - 1)))
    opt_g = torch.optim.Adam(G.parameters(), lr=lr_g, betas=betas, weight_decay=wd)
    opt_d = torch.optim.Adam(D.parameters(), lr=lr_d, betas=betas, weight_decay=wd)
    bce = torch.nn.functional.binary_cross_entropy
    hist = []
    for epoch in range(1, epochs + 1):
        order, rec = rng.permutation(len(X)), []
        for s in range(0, len(X), batch):
            real = X[order[s:s + batch]]
            b = len(real)
            ones, zeros = torch.ones(b, 1, dtype=torch.float64), torch.zeros(b, 1, dtype=torch.float64)
            z = torch.from_numpy(rng.normal(size=(b, n)))
            opt_d.zero_grad()
            loss_real = bce(D(real), ones)
            loss_real.backward()
            loss_fake = bce(D(G(z).detach()), zeros)
            loss_fake.backward()
            opt_d.step()
            opt_g.zero_grad()
            loss_g = bce(D(G(z)), ones)
            loss_g.backward()
            opt_g.step()
            rec.append((loss_real.item(), loss_fake.item(), loss_g.item()))
        r = np.mean(rec, axis=0)
        hist.append({"epoch": epoch, "loss_d_real": float(r[0]), "loss_d_fake": float(r[1]), "loss_g": float(r[2])})
    return G, D, hist


def attack_score(D, X):
    """1 − D(x): high = attack (D was trained to call benign rows real)."""
    with torch.no_grad():
        return 1.0 - D(torch.as_tensor(np.asarray(X), dtype=torch.float64)).squeeze(-1).numpy()
