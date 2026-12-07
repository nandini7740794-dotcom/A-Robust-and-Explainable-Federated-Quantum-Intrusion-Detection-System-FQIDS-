"""VQC-style quantum baseline, OUR CONFIGURATION (I15 §VQC, user decision 2026-11-23 option (b); client confirmation pending).

Why "our configuration": S4 §12 asks for a VQC / VQCNN-style baseline (ref [13]); the [13] PDF is unavailable and QML-IDS
(Abreu et al. 2024) lists only option sets (Table I: ZZFeatureMap, RealAmplitudes, Adam, …) without settings. We choose one
option from each set and Qiskit's defaults:
- q = 4 qubits on the first 4 PCA angles of the chain (PCA components are nested, so these equal a 4-component PCA);
- ZZFeatureMap(4, reps=2, entanglement="full"): per rep, H; P(2x_i); for i < j: CX, P(2(π − x_i)(π − x_j)), CX;
- RealAmplitudes(4, reps=3), Qiskit default entanglement "reverse_linear": RY layer, CX(i, i+1) for i = q−2 … 0, …, final RY;
- readout ⟨Z₀⟩ → sigmoid(a·⟨Z₀⟩ + c) (the same head as FQIDS), BCE, Adam; tuned with the FQIDS protocol (lr × batch × ratio
  grid, 5-fold CV, QGAN resampling) and trained centralized, as in QML-IDS.
Trainable parameters: 4·(3 + 1) + 2 = 18.
"""
import numpy as np
import pennylane as qml
import torch

from fqids.models.qnn import float64_default

Q, REPS_ZZ, REPS_RA = 4, 2, 3


def zz_feature_map(x, q):
    for _ in range(REPS_ZZ):
        for i in range(q):
            qml.Hadamard(wires=i)
            qml.PhaseShift(2.0 * x[..., i], wires=i)
        for i in range(q):
            for j in range(i + 1, q):
                qml.CNOT(wires=[i, j])
                qml.PhaseShift(2.0 * (np.pi - x[..., i]) * (np.pi - x[..., j]), wires=j)
                qml.CNOT(wires=[i, j])


def real_amplitudes(w, q):
    for r in range(REPS_RA + 1):
        for i in range(q):
            qml.RY(w[r, i], wires=i)
        if r < REPS_RA:
            for i in reversed(range(q - 1)):
                qml.CNOT(wires=[i, i + 1])


class VQC(torch.nn.Module):
    """VQC-style baseline; ``forward(x)`` takes the chain's k angles and uses the first 4."""

    def __init__(self, k, rng, init_std=0.1):
        super().__init__()
        if k < Q:
            raise ValueError(f"need at least {Q} PCA components, got {k}")
        self.k, self.q = k, Q
        self.w = torch.nn.Parameter(torch.from_numpy(rng.normal(0.0, init_std, size=(REPS_RA + 1, Q))))
        self.a = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.c = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        dev = qml.device("default.qubit", wires=Q)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x, w):
            zz_feature_map(x, Q)
            real_amplitudes(w, Q)
            return qml.expval(qml.PauliZ(0))

        self.qnode = circuit

    def forward(self, x):
        x = torch.as_tensor(x, dtype=torch.float64)[..., :Q]
        with float64_default():
            z = self.qnode(x, self.w)
        return torch.sigmoid(self.a * z + self.c)

    def n_params(self):
        return self.w.numel() + 2

    def depth(self):
        x = torch.zeros(Q, dtype=torch.float64)
        with float64_default():
            return int(qml.specs(self.qnode)(x, self.w.detach())["resources"].depth)
