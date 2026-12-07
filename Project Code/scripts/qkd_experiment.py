"""Eavesdropper detection and key rate of the simulated BB84 (I11 step 7.5, S4 §10, §21).

``qkd.sessions`` sessions for each eve_frac in {0} ∪ ``qkd.eve_fractions``; one row per
eve_frac in results/qkd_experiment.csv: QBER distribution (mean, std, quantiles), abort
(detection) rate split by reason, sifted rate, key rate, key time and key bytes per round.
Run from the project root: .venv/bin/python scripts/qkd_experiment.py [--seed S]
"""
import argparse

import numpy as np
import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.privacy.qkd import bb84


def summarize(sessions, eve_frac, n_raw, key_bits, n_clients):
    """One summary row for a list of bb84 session dicts."""
    qber = np.array([s["qber"] for s in sessions])
    reasons = pd.Series([s["abort_reason"] for s in sessions])
    return {
        "eve_frac": eve_frac, "sessions": len(sessions),
        "qber_mean": qber.mean(), "qber_std": qber.std(ddof=1),
        **{f"qber_p{p}": np.percentile(qber, p) for p in (5, 25, 50, 75, 95)},
        "abort_rate": np.mean([s["aborted"] for s in sessions]),
        "abort_qber_rate": float((reasons == "qber").mean()),
        "abort_too_short_rate": float((reasons == "too_short").mean()),
        "sifted_rate_mean": np.mean([s["sifted"] for s in sessions]) / n_raw,
        "key_rate_mean": np.mean([s["key_rate"] for s in sessions]),
        "key_time_ms_mean": 1000 * np.mean([s["time_s"] for s in sessions]),
        "key_bytes_per_client_round": key_bits // 8,
        "key_bytes_per_round": key_bits // 8 * n_clients,
    }


def main():
    """Run the experiment and write results/qkd_experiment.csv."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=load_defaults()["seeds"]["main"][0])
    args = ap.parse_args()
    cfg = load_defaults()
    q = cfg["qkd"]
    rows = []
    for eve_frac in [0.0] + list(q["eve_fractions"]):
        rng = np.random.default_rng(args.seed + cfg["seeds"]["qkd_offset"])
        sessions = [bb84(q["raw_qubits"], q["channel_flip"], eve_frac, rng) for _ in range(q["sessions"])]
        rows.append(summarize(sessions, eve_frac, q["raw_qubits"], q["key_bits"], cfg["fl"]["clients"]))
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / cfg["paths"]["results"] / "qkd_experiment.csv", index=False, float_format="%.6g")
    print(out[["eve_frac", "qber_mean", "abort_rate", "abort_qber_rate", "abort_too_short_rate",
               "sifted_rate_mean", "key_rate_mean", "key_time_ms_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
