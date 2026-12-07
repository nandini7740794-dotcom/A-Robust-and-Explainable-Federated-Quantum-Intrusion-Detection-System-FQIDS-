"""Throughput benchmarks on this CPU (I11 step 0.6).

Measurements (samples/s), each written as CSV rows:
  qnn_train_qubit   - QNN fwd+bwd on default.qubit, RY-RZ + CNOT-ring ansatz (D10)
  qnn_train_mixed   - same circuit on default.mixed, noise-free
  qnn_train_mixed_noisy - default.mixed with a depolarizing channel after every gate
                      (p = noise.rho_ablation_p), fwd+bwd (rho ablation, B7)
  qnn_fold5_mixed_noisy - circuit folded to scale max(noise.fold_scales) (= 5), then the
                      depolarizing channel inserted, forward only (noise sweep, B8)
  qgan_gen_train    - QGAN patch generator fwd+bwd (qgan: qubits, layers, batch)

Settings come from configs/defaults.yaml; k = 16 and the batch sizes / repetitions
are the values of the original benchmark script.
Usage: bench_qnn.py --out FILE --mode single|parallel --copy N
"""
import argparse
import csv
import math
import time

import pennylane as qml
import torch

from fqids.config import load_defaults

K = 16                      # PCA k used for all timing (original benchmark value)
BATCHES = [64, 512]         # original benchmark batch sizes
REPS = {"default.qubit": 10, "default.mixed": 5}   # original benchmark repetitions


def ansatz_layer(w_l, q):
    """One RY-RZ layer on every qubit followed by a CNOT ring (D10)."""
    for i in range(q):
        qml.RY(w_l[..., i, 0], wires=i)
        qml.RZ(w_l[..., i, 1], wires=i)
    for i in range(q):
        qml.CNOT(wires=[i, (i + 1) % q])


def qnn_body(x, w, q, n_layers):
    """Re-upload blocks: AngleEmbedding(Y) then L ansatz layers, per block."""
    n_blocks = w.shape[-4]
    for b in range(n_blocks):
        qml.AngleEmbedding(x[..., b * q:(b + 1) * q], wires=range(q), rotation="Y")
        for l in range(n_layers):
            ansatz_layer(w[..., b, l, :, :], q)


def make_qnn(dev_name, q, n_layers, fold_scale=1, noise_p=0.0):
    """Build the QNN QNode, optionally folded to an odd scale and with depolarizing noise."""
    dev = qml.device(dev_name, wires=q)
    n_fold = (fold_scale - 1) // 2

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circ(x, w):
        """QNN circuit returning <Z0>."""
        qnn_body(x, w, q, n_layers)
        for _ in range(n_fold):
            qml.adjoint(qnn_body)(x, w, q, n_layers)
            qnn_body(x, w, q, n_layers)
        return qml.expval(qml.PauliZ(0))

    if noise_p > 0:
        circ = qml.noise.insert(circ, qml.DepolarizingChannel, noise_p, position="all")
    return circ


def time_loop(step, reps):
    """Run ``step`` once to warm up, then return the mean seconds per call over ``reps``."""
    step()
    t = time.perf_counter()
    for _ in range(reps):
        step()
    return (time.perf_counter() - t) / reps


def bench_qnn(dev_name, batch, q, n_layers, train=True, fold_scale=1, noise_p=0.0):
    """Samples/s of the QNN, fwd+bwd (train) or forward only."""
    n_blocks = math.ceil(K / q)
    circ = make_qnn(dev_name, q, n_layers, fold_scale, noise_p)
    w = (0.1 * torch.randn(n_blocks, n_layers, q, 2)).requires_grad_()
    x = torch.rand(batch, n_blocks * q) * torch.pi
    y = torch.randint(0, 2, (batch,)).float()

    def step():
        """One fwd(+bwd) pass."""
        if not train:
            with torch.no_grad():
                return circ(x, w)
        p = torch.sigmoid(circ(x, w))
        torch.nn.functional.binary_cross_entropy(p, y.to(p.dtype)).backward()

    return batch / time_loop(step, REPS[dev_name])


def make_patch(q, n_layers):
    """One QGAN sub-generator: AngleEmbedding(z) then ansatz layers, returns <Z_i> for all i."""
    dev = qml.device("default.qubit", wires=q)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def patch(z, w):
        """Patch circuit."""
        qml.AngleEmbedding(z, wires=range(q), rotation="Y")
        for l in range(n_layers):
            ansatz_layer(w[l], q)
        return [qml.expval(qml.PauliZ(i)) for i in range(q)]

    return patch


def bench_qgan(batch, q, n_layers):
    """Samples/s of the QGAN patch generator (P = ceil(k/q) patches), fwd+bwd."""
    n_patch = math.ceil(K / q)
    patch = make_patch(q, n_layers)
    ws = [(0.1 * torch.randn(n_layers, q, 2)).requires_grad_() for _ in range(n_patch)]

    def step():
        """Generate one batch and backprop a scalar through all patches."""
        z = torch.rand(batch, q) * 2 * torch.pi
        out = torch.cat([torch.stack(patch(z, w), dim=-1) for w in ws], dim=-1)[:, :K]
        ((out + 1) * torch.pi / 2).sum().backward()

    return batch / time_loop(step, REPS["default.qubit"])


def measurements(cfg):
    """Yield (name, device, batch, samples_per_s) for all five measurements."""
    q, L = cfg["qnn"]["qubits"], cfg["qnn"]["layers_per_block"]
    p = cfg["noise"]["rho_ablation_p"]
    scale = max(cfg["noise"]["fold_scales"])
    for batch in BATCHES:
        yield "qnn_train_qubit", "default.qubit", batch, bench_qnn("default.qubit", batch, q, L)
        yield "qnn_train_mixed", "default.mixed", batch, bench_qnn("default.mixed", batch, q, L)
        yield ("qnn_train_mixed_noisy", "default.mixed", batch,
               bench_qnn("default.mixed", batch, q, L, noise_p=p))
        yield ("qnn_fold5_mixed_noisy", "default.mixed", batch,
               bench_qnn("default.mixed", batch, q, L, train=False, fold_scale=scale, noise_p=p))
    g = cfg["qgan"]
    yield "qgan_gen_train", "default.qubit", g["batch"], bench_qgan(g["batch"], g["qubits"], g["layers"])


def main():
    """Run all measurements and write CSV rows to --out."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["single", "parallel"], required=True)
    ap.add_argument("--copy", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.copy)
    torch.set_num_threads(4)  # matches OMP_NUM_THREADS=4 in bench_parallel.sh
    with open(args.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["measurement", "device", "batch", "mode", "copy", "samples_per_s"])
        for name, dev, batch, rate in measurements(load_defaults()):
            wr.writerow([name, dev, batch, args.mode, args.copy, f"{rate:.1f}"])
            print(f"{args.mode} copy={args.copy} {name:22s} {dev:14s} batch={batch:4d}: {rate:9.1f} samples/s", flush=True)


if __name__ == "__main__":
    main()
