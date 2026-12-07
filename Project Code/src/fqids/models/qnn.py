"""Quantum neural network classifier (I11 step 5.1, S4 §8, D10).

q qubits, B = ceil(k/q) data re-uploading blocks. Block b: AngleEmbedding (RY) of
x[b·q:(b+1)·q], then L layers of {rotation on every qubit; CNOT ring}. The rotation has
``qnn.rotations`` angles: 3 = Rot(φ, θ, ω) (manuscript Table 2: P = 3·q·L·B + 2 = 24B + 2),
2 = RY·RZ (runs before 2026-12-04), 1 = RY (QGAN generator, Table 24). Readout
sigmoid(a·⟨Z₀⟩ + c) with trainable a (init 1) and c (init 0); circuit weights ~ N(0, init_std).

All circuit evaluation runs with torch's default dtype set to float64: PennyLane 0.45
builds the RZ eigenvalues with the default complex dtype, which is complex64 under the
float32 default and makes ``default.mixed`` disagree with ``default.qubit`` by ~1e-7.
"""
import contextlib
import math

import pennylane as qml
import torch

from fqids.config import load_defaults


@contextlib.contextmanager
def float64_default():
    """Temporarily set torch's default dtype to float64."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def rotation(w_i, wire):
    """Single-qubit rotation with 1 (RY), 2 (RY, RZ) or 3 (Rot = RZ·RY·RZ) angles in the last axis."""
    n = w_i.shape[-1]
    if n == 3:
        qml.Rot(w_i[..., 0], w_i[..., 1], w_i[..., 2], wires=wire)
    elif n == 2:
        qml.RY(w_i[..., 0], wires=wire)
        qml.RZ(w_i[..., 1], wires=wire)
    elif n == 1:
        qml.RY(w_i[..., 0], wires=wire)
    else:
        raise ValueError(f"unsupported number of rotation angles {n}")


def ansatz_layer(w_l, q):
    """Rotation on every qubit i (angles w[..., i, :]), then CNOT(i, (i+1) mod q) for every i."""
    for i in range(q):
        rotation(w_l[..., i, :], i)
    for i in range(q):
        qml.CNOT(wires=[i, (i + 1) % q])


def circuit_body(x, w, q, n_blocks, n_layers):
    """All re-upload blocks: AngleEmbedding(Y) of the block's inputs, then L ansatz layers."""
    for b in range(n_blocks):
        qml.AngleEmbedding(x[..., b * q:(b + 1) * q], wires=range(q), rotation="Y")
        for l in range(n_layers):
            ansatz_layer(w[..., b, l, :, :], q)


class QNN(torch.nn.Module):
    """Re-uploading QNN; ``forward(x)`` returns P(attack) in (0, 1)."""

    def __init__(self, k, qubits=None, layers_per_block=None, device="default.qubit", rng=None, noise_p=0.0,
                 rotations=None):
        """Build the circuit for k inputs; defaults for qubits / layers / init std come from ``qnn:``.

        ``noise_p`` > 0 (needs ``device="default.mixed"``) inserts a depolarizing channel of
        strength p after every gate (``qml.noise.insert``, as benchmark 0.6), for the ρ
        noise-aware ablation (E18).

        ``rng`` (np.random.Generator) draws the initial weights; without it torch's
        global generator (seeded by ``seed_all``) is used.
        """
        super().__init__()
        cfg = load_defaults()["qnn"]
        self.k = k
        self.q = qubits or cfg["qubits"]
        self.n_layers = layers_per_block or cfg["layers_per_block"]
        self.n_rot = rotations or cfg["rotations"]
        self.n_blocks = math.ceil(k / self.q)
        self.device_name, self.noise_p = device, float(noise_p)
        if self.noise_p > 0 and device != "default.mixed":
            raise ValueError("noise_p > 0 needs device='default.mixed'")
        shape = (self.n_blocks, self.n_layers, self.q, self.n_rot)
        if rng is not None:
            w0 = torch.from_numpy(rng.normal(0.0, cfg["init_std"], size=shape))
        else:
            w0 = torch.randn(shape, dtype=torch.float64) * cfg["init_std"]
        self.w = torch.nn.Parameter(w0.to(torch.float64))
        self.a = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.c = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.qnode = self._make_qnode()

    def _make_qnode(self):
        """Create the torch/backprop QNode returning ⟨Z₀⟩."""
        dev = qml.device(self.device_name, wires=self.q)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x, w):
            """Re-uploading circuit, readout ⟨Z₀⟩."""
            circuit_body(x, w, self.q, self.n_blocks, self.n_layers)
            return qml.expval(qml.PauliZ(0))

        if self.noise_p > 0:
            return qml.noise.insert(circuit, qml.DepolarizingChannel, self.noise_p, position="all")
        return circuit

    def pad(self, x):
        """Cast to float64 and zero-pad the last dimension from k to B·q."""
        x = torch.as_tensor(x, dtype=torch.float64)
        extra = self.n_blocks * self.q - x.shape[-1]
        return torch.nn.functional.pad(x, (0, extra)) if extra > 0 else x

    def expval(self, x, w_override=None):
        """⟨Z₀⟩ for inputs x; ``w_override`` of shape (batch, B, L, q, rotations) replaces the weights."""
        w = self.w if w_override is None else w_override
        with float64_default():
            return self.qnode(self.pad(x), w)

    def forward(self, x, w_override=None):
        """sigmoid(a·⟨Z₀⟩ + c)."""
        return torch.sigmoid(self.a * self.expval(x, w_override) + self.c)

    def n_params(self):
        """Trainable parameter count: B·L·q·rotations + 2."""
        return self.n_blocks * self.n_layers * self.q * self.n_rot + 2

    def depth(self):
        """Circuit depth from ``qml.specs`` (resources depth) for one input."""
        x = torch.zeros(self.n_blocks * self.q, dtype=torch.float64)
        with float64_default():
            specs = qml.specs(self.qnode)(x, self.w.detach())
        return int(specs["resources"].depth)
