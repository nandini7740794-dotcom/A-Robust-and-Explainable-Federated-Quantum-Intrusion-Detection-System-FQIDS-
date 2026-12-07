"""Tests for the simulated BB84 protocol (I11 step 7.3)."""
import numpy as np
import pytest

from fqids.config import load_defaults
from fqids.privacy.qkd import bb84, h2

Q = load_defaults()["qkd"]
SEEDS = load_defaults()["seeds"]


def sessions(eve_frac, n_runs=200):
    """200 sessions with the default raw qubits and channel flip, fixed QKD seed."""
    rng = np.random.default_rng(0 + SEEDS["qkd_offset"])
    return [bb84(Q["raw_qubits"], Q["channel_flip"], eve_frac, rng) for _ in range(n_runs)]


@pytest.fixture(scope="module")
def no_eve():
    """200 sessions without an eavesdropper."""
    return sessions(0.0)


@pytest.fixture(scope="module")
def full_eve():
    """200 sessions with intercept-resend on every qubit."""
    return sessions(1.0)


def test_no_eve(no_eve):
    """No Eve: mean QBER 0.02 ± 0.01; never a QBER abort; a short key only from sampling noise; keys are 32 bytes.

    With n_rem ≈ 461 and f_EC = 1.16 (manuscript Eq. 13) a 256-bit key needs the *estimated* QBER below ≈ 3.2 %;
    estimated from ≈ 51 compared bits, it exceeds that in roughly a quarter of honest sessions at 2 % noise
    (measured 0.21 here). The server re-keys once (manuscript Table 14), so a node skips a round only when two
    sessions in a row are short (≈ 0.05).
    """
    assert abs(np.mean([s["qber"] for s in no_eve]) - 0.02) <= 0.01
    assert not any(s.get("abort_reason") == "qber" for s in no_eve)
    short = np.mean([s["aborted"] for s in no_eve])
    assert 0.10 <= short <= 0.35 and short ** 2 <= 0.10
    keys = [s["key"] for s in no_eve if not s["aborted"]]
    assert keys and all(isinstance(k, bytes) and len(k) == 32 for k in keys)


def test_full_eve(full_eve):
    """Full intercept-resend: mean QBER 0.25 ± 0.05 and abort rate ≥ 0.95."""
    assert abs(np.mean([s["qber"] for s in full_eve]) - 0.25) <= 0.05
    assert np.mean([s["aborted"] for s in full_eve]) >= 0.95


def test_session_fields(no_eve):
    """Each session reports the required fields; key_rate = 256/1024 when not aborted."""
    s = next(x for x in no_eve if not x["aborted"])
    assert {"key", "qber", "sifted", "aborted", "abort_reason", "key_rate", "time_s"} <= set(s)
    assert s["key_rate"] == Q["key_bits"] / Q["raw_qubits"] and s["abort_reason"] is None
    aborted = [x for x in no_eve if x["aborted"]]
    assert all(x["key_rate"] == 0.0 and x["abort_reason"] in {"qber", "too_short"} for x in aborted)


def test_deterministic_and_entropy():
    """Same rng seed → same key; h₂(0.5) = 1 and h₂(0) = 0."""
    a = bb84(1024, 0.02, 0.0, np.random.default_rng(7))
    b = bb84(1024, 0.02, 0.0, np.random.default_rng(7))
    assert a["key"] == b["key"]
    assert h2(0.5) == 1.0 and h2(0.0) == 0.0
