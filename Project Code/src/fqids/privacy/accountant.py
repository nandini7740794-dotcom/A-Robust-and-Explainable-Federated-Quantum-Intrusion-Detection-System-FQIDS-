"""RDP accounting for client-level DP-SGD (I11 step 7.2, S4 §10).

The noise multiplier σ is chosen for the worst case of training for every round:
steps = max_rounds · E · ⌈1/q⌉ (Poisson sampling rate q = batch / n_client). The ε
actually spent is recomputed from the steps a client really took.
"""
import math

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


def worst_case_steps(max_rounds, local_epochs, q):
    """Upper bound on a client's DP steps: max_rounds · E · ⌈1/q⌉."""
    return max_rounds * local_epochs * math.ceil(1 / q)


def sigma_for_epsilon(eps, delta, q, steps):
    """Noise multiplier σ that keeps the RDP ε of ``steps`` Poisson steps at rate q below ``eps``."""
    return get_noise_multiplier(target_epsilon=eps, target_delta=delta, sample_rate=q,
                                steps=steps, accountant="rdp")


def spent_epsilon(sigma, q, actual_steps, delta):
    """ε spent after ``actual_steps`` Poisson steps with noise multiplier σ (RDP accountant)."""
    if actual_steps == 0:
        return 0.0
    acc = RDPAccountant()
    acc.history = [(sigma, q, actual_steps)]
    return float(acc.get_epsilon(delta=delta))
