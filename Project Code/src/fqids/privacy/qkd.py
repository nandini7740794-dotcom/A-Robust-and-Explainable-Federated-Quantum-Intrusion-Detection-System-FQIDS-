"""Simulated BB84 key exchange per client per round (I11 step 7.3, S4 §10, E6, E28).

1. Alice draws random bits and bases; Eve intercept-resends a fraction ``eve_frac`` of the
   qubits (random basis; a wrong basis re-prepares a random bit); Bob measures in random
   bases (a basis mismatch with the arriving state gives a random bit); the channel flips
   each of Bob's bits with probability ``flip``.
2. Sift: keep positions where Alice's and Bob's bases match.
3. Reveal a random ``sample_frac`` of the sifted bits to estimate the QBER, then discard
   them; abort if QBER > ``abort_qber``.
4. Error correction by leakage: leaked = ⌈n_rem · h₂(QBER) · ec_efficiency⌉; Bob's key := Alice's.
5. Privacy amplification: Toeplitz matrix (key_bits × n_rem) from public random bits;
   key = (T · bits) mod 2 → key_bits/8 bytes; abort ("too_short") if n_rem − leaked < key_bits.
6. key_rate = key_bits / n (0 if aborted).
The quantum channel is simulated. Callers use ``default_rng(seed + qkd_offset)``.
"""
import math
import time

import numpy as np
from scipy.linalg import toeplitz

from fqids.config import load_defaults


def h2(p):
    """Binary entropy in bits (h₂(0) = h₂(1) = 0)."""
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def transmit(n, flip, eve_frac, rng):
    """Steps 1–2: return Alice's and Bob's sifted bits."""
    a_bits, a_basis = rng.integers(0, 2, n), rng.integers(0, 2, n)
    bits, basis = a_bits.copy(), a_basis.copy()
    eve = rng.random(n) < eve_frac
    e_basis = rng.integers(0, 2, n)
    e_bits = np.where(e_basis == a_basis, a_bits, rng.integers(0, 2, n))
    bits[eve], basis[eve] = e_bits[eve], e_basis[eve]
    b_basis = rng.integers(0, 2, n)
    b_bits = np.where(b_basis == basis, bits, rng.integers(0, 2, n))
    b_bits = b_bits ^ (rng.random(n) < flip)
    keep = a_basis == b_basis
    return a_bits[keep], b_bits[keep]


def amplify(bits, key_bits, rng):
    """Toeplitz hashing of ``bits`` to ``key_bits`` bits (public random seed bits from rng)."""
    seed = rng.integers(0, 2, key_bits + len(bits) - 1)
    T = toeplitz(seed[:key_bits][::-1], seed[key_bits - 1:])
    return (T.astype(np.int64) @ bits.astype(np.int64)) % 2


def bb84(n, flip, eve_frac, rng, cfg=None):
    """One BB84 session; returns dict(key, qber, sifted, aborted, abort_reason, key_rate, time_s, …)."""
    cfg = cfg or load_defaults()["qkd"]
    t0 = time.perf_counter()
    alice, bob = transmit(n, flip, eve_frac, rng)
    n_sample = math.ceil(cfg["sample_frac"] * len(alice))
    reveal = np.zeros(len(alice), bool)
    reveal[rng.choice(len(alice), n_sample, replace=False)] = True
    qber = float(np.mean(alice[reveal] != bob[reveal])) if n_sample else 1.0
    alice = alice[~reveal]
    out = {"key": None, "qber": qber, "sifted": int(len(reveal)), "n_sample": n_sample,
           "n_remaining": int(len(alice)), "leaked": None, "aborted": True, "abort_reason": None,
           "key_rate": 0.0}
    if qber > cfg["abort_qber"]:
        out["abort_reason"] = "qber"
    else:
        out["leaked"] = math.ceil(len(alice) * (1 + cfg["ec_efficiency"]) * h2(qber))
        if len(alice) - out["leaked"] < cfg["key_bits"]:
            out["abort_reason"] = "too_short"
        else:
            key = amplify(alice, cfg["key_bits"], rng)
            out.update(key=np.packbits(key.astype(np.uint8)).tobytes(), aborted=False,
                       key_rate=cfg["key_bits"] / n)
    out["time_s"] = time.perf_counter() - t0
    return out
