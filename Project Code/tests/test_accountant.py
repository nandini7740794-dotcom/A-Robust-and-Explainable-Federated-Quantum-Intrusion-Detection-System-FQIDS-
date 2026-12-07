"""Tests for the RDP accountant wrapper (I11 step 7.2)."""
import pytest
from opacus.accountants import RDPAccountant

from fqids.config import load_defaults
from fqids.privacy.accountant import sigma_for_epsilon, spent_epsilon, worst_case_steps

CFG = load_defaults()
DELTA = CFG["dp"]["delta"]
Q = CFG["smoke"]["batch"] / 2000          # batch 64 on a 2,000-row client
STEPS = worst_case_steps(CFG["fl"]["max_rounds"], CFG["fl"]["local_epochs"], Q)


def test_worst_case_steps():
    """steps = max_rounds · E · ceil(1/q): 100 · 5 · ceil(31.25) = 16,000."""
    assert STEPS == 100 * 5 * 32


@pytest.mark.parametrize("eps", CFG["dp"]["epsilons"])
def test_spent_within_target(eps):
    """The ε spent at the computed σ over the worst-case steps is ≤ target + 1e-3."""
    sigma = sigma_for_epsilon(eps, DELTA, Q, STEPS)
    assert spent_epsilon(sigma, Q, STEPS, DELTA) <= eps + 1e-3


def test_epsilon_decreases_with_sigma():
    """ε falls as σ rises."""
    eps = [spent_epsilon(s, Q, STEPS, DELTA) for s in (0.6, 0.8, 1.0, 1.5, 2.0, 4.0)]
    assert all(a > b for a, b in zip(eps, eps[1:]))


def test_matches_stepwise_accountant():
    """One history entry with n steps equals n individual accountant steps; fewer steps spend less."""
    acc = RDPAccountant()
    for _ in range(50):
        acc.step(noise_multiplier=1.1, sample_rate=Q)
    assert abs(acc.get_epsilon(DELTA) - spent_epsilon(1.1, Q, 50, DELTA)) < 1e-9
    assert spent_epsilon(1.1, Q, 50, DELTA) < spent_epsilon(1.1, Q, 500, DELTA)
    assert spent_epsilon(1.1, Q, 0, DELTA) == 0.0
