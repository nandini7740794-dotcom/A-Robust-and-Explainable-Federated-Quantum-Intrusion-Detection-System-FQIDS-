"""Noise models and zero-noise extrapolation for the trained QNN (I11 Phase 12, S4 §11).

Order (I11 Phase 12):
1. Fold first: scale s = 2n + 1 runs ``body`` then n × (adjoint(body), body) (global unitary folding).
2. Then insert noise after every operation (``qml.noise.insert``, position "all") on ``default.mixed``:
   depolarizing p or amplitude damping γ. Readout flip r acts on the measured bit:
   p1' = p1(1 − r) + (1 − p1) r, i.e. ⟨Z⟩' = (1 − 2r)⟨Z⟩.
3. Exact ⟨Z₀⟩ at each scale; shots are sampled separately per scale: k ~ Binomial(N, (1 + ⟨Z⟩)/2),
   estimate 2k/N − 1. Shot variance (1 − ⟨Z⟩²)/N.
4. Extrapolate to s = 0: Richardson (quadratic through the 3 points) and linear least squares.
   Both are linear in the inputs: z₀ = Σ wᵢ zᵢ, so the estimator variance is Σ wᵢ² Var(zᵢ).
"""
import numpy as np
import pennylane as qml
import torch

from fqids.models.qnn import circuit_body, float64_default

CHANNELS = {"depolarizing": qml.DepolarizingChannel, "amplitude_damping": qml.AmplitudeDamping}


def folded_body(x, w, q, n_blocks, n_layers, scale):
    """Circuit body folded to odd ``scale``: U (U† U)^n."""
    if scale < 1 or scale % 2 == 0:
        raise ValueError(f"scale must be an odd positive integer, got {scale}")
    circuit_body(x, w, q, n_blocks, n_layers)
    for _ in range((scale - 1) // 2):
        qml.adjoint(circuit_body)(x, w, q, n_blocks, n_layers)
        circuit_body(x, w, q, n_blocks, n_layers)


def combined_channel(p, gamma, wires):
    """Depolarising p then amplitude damping γ on one wire (manuscript Table 2 noise model)."""
    qml.DepolarizingChannel(p, wires=wires)
    qml.AmplitudeDamping(gamma, wires=wires)


def noisy_expval_fn(q, n_blocks, n_layers, scale, channel=None, strength=0.0):
    """Function (x, w) → exact ⟨Z₀⟩ on default.mixed for the folded, noisy circuit.

    ``channel`` "combined" takes ``strength`` = (p, γ): depolarising p and amplitude damping γ after every gate."""
    dev = qml.device("default.mixed", wires=q)

    @qml.qnode(dev, interface="torch", diff_method=None)
    def circ(x, w):
        folded_body(x, w, q, n_blocks, n_layers, scale)
        return qml.expval(qml.PauliZ(0))

    if channel == "combined":
        p, g = strength
        if p > 0 or g > 0:
            circ = qml.noise.insert(circ, combined_channel, [p, g], position="all")
    elif channel is not None and strength > 0:
        circ = qml.noise.insert(circ, CHANNELS[channel], strength, position="all")
    return circ


def readout(z, r):
    """⟨Z⟩ after a symmetric readout bit flip with probability r."""
    return (1.0 - 2.0 * r) * np.asarray(z, dtype=float)


def sample_shots(z, shots, rng):
    """Finite-shot estimate of ⟨Z⟩: 2·Binomial(N, (1 + z)/2)/N − 1."""
    p0 = np.clip((1.0 + np.asarray(z, dtype=float)) / 2.0, 0.0, 1.0)
    return 2.0 * rng.binomial(shots, p0) / shots - 1.0


def extrapolation_weights(scales, method):
    """Weights w with z(0) = Σ wᵢ z(sᵢ): ``richardson`` (degree len−1 polynomial) or ``linear`` (least squares)."""
    s = np.asarray(scales, dtype=float)
    deg = len(s) - 1 if method == "richardson" else 1 if method == "linear" else None
    if deg is None:
        raise ValueError(f"unknown method {method!r}")
    V = np.vander(s, deg + 1, increasing=True)          # columns 1, s, s², …
    return np.linalg.pinv(V)[0]                          # intercept row of the least-squares solve


def extrapolate(z_by_scale, scales, method):
    """Zero-noise estimate; ``z_by_scale`` has shape (n_scales, n_rows)."""
    return extrapolation_weights(scales, method) @ np.asarray(z_by_scale, dtype=float)


def qnn_expvals(model, X, scale, channel=None, strength=0.0, chunk=1000):
    """Exact noisy ⟨Z₀⟩ of a trained ``QNN`` on rows X at one fold scale (no gradients)."""
    fn = noisy_expval_fn(model.q, model.n_blocks, model.n_layers, scale, channel, strength)
    out = []
    with torch.no_grad(), float64_default():
        w = model.w.detach()
        for s in range(0, len(X), chunk):
            out.append(np.atleast_1d(fn(model.pad(X[s:s + chunk]), w).numpy()))
    return np.concatenate(out)


def count_ops(q, n_blocks, n_layers, scale, n_rot=3):
    """Number of operations in the folded tape (expanded), for the folding test and the cost log."""
    x = torch.zeros(n_blocks * q, dtype=torch.float64)
    w = torch.zeros((n_blocks, n_layers, q, n_rot), dtype=torch.float64)
    tape = qml.tape.make_qscript(folded_body)(x, w, q, n_blocks, n_layers, scale)
    return len(tape.expand(depth=5).operations)
