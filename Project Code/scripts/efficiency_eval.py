"""Efficiency and scalability (I11 Phase 16, S4 §18) → results/efficiency_*.csv.

  .venv/bin/python scripts/efficiency_eval.py --from-runs     # any time: round breakdown, bytes, scaling (from logs)
  .venv/bin/python scripts/efficiency_eval.py --latency       # ONLY on an idle machine (refuses if load ≥ max_load)

--from-runs (reads finished runs, nothing is re-run):
  efficiency_rounds.csv   per dataset: mean ± std per-round seconds for local training, QGAN, DP, QKD, encryption,
                          aggregation (main FQIDS, seeds 0–9) and rounds to stop;
  efficiency_comm.csv     payload bytes per client per round (asserted = 4·params), AEAD overhead per update
                          (asserted = 28), bytes per round and in total over all rounds, per run;
  efficiency_scaling.csv  per-round time vs number of clients (sens-clients5/20/50 and main = 10).
  efficiency_qgan_per_node.csv  generator training seconds per node (nodes where the QGAN ran), per seed.
--latency (batch size 1, ``efficiency.warmup`` warm-up and ``efficiency.timed`` timed runs; mean, std, p95):
  efficiency_latency.csv  PCA chain transform of one row, QNN circuit simulation of one row, full pipeline; throughput
                          at batch 1,000; peak RSS; parameter count; machine load recorded. SHAP seconds per explanation
                          come from results/xai.csv. Every quantum timing is a SIMULATOR timing (label column).
"""
import argparse
import glob
import json
import os
import resource
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.paper_targets_ref import privacy_timing_ms
from fqids.preprocess import Chain

PHASES = ["time_train_s", "time_qgan_s", "time_dp_s", "time_qkd_s", "time_encrypt_s", "time_aggregate_s"]
# time_dp_s is the part of time_train_s spent under DP, and time_qgan_s is a one-off cost logged in round 1 only.
ROUND_PHASES = ["time_train_s", "time_qkd_s", "time_encrypt_s", "time_aggregate_s"]


def qgan_node_times(rd):
    """Per-node generator training seconds from prepare_log.json (nodes where the QGAN actually ran)."""
    p = rd / "prepare_log.json"
    if not p.exists():
        return []
    return [n["time_s"] for n in json.loads(p.read_text()) if n.get("strategy") == "qgan" and n.get("status") == "resampled"]


def newest(cfg, exp, ds, seed):
    """Newest measured training run folder or None."""
    root = PROJECT_ROOT / cfg["paths"]["runs"]
    hits = sorted(root.glob(f"{exp}_{ds}_{seed}_*/metrics.json"))
    return hits[-1].parent if hits else None


def from_runs(cfg):
    """Round breakdown, communication and client scaling from finished runs."""
    res = PROJECT_ROOT / cfg["paths"]["results"]
    rounds, comm, scale, qgan = [], [], [], []
    overhead = cfg["gates"]["aead_overhead"]
    for ds in ("unsw", "cicids"):
        for seed in cfg["seeds"]["main"]:
            rd = newest(cfg, "main", ds, seed)
            if rd is None:
                continue
            pr, m = pd.read_csv(rd / "per_round.csv"), json.loads((rd / "metrics.json").read_text())
            sent = pr.n_participants - pr.n_aborted
            assert (pr.bytes == sent * 4 * m["n_params"]).all(), rd.name
            assert (pr.overhead == sent * overhead).all(), rd.name
            rounds.append({"dataset": ds, "seed": seed, "rounds": len(pr), **{p: pr[p].mean() for p in PHASES},
                           "round_total_s": pr[ROUND_PHASES].sum(axis=1).mean()})
            qgan.extend({"dataset": ds, "seed": seed, "time_s": t} for t in qgan_node_times(rd))
            comm.append({"dataset": ds, "seed": seed, "n_params": m["n_params"], "payload_bytes_per_update": 4 * m["n_params"],
                         "aead_overhead_per_update": overhead, "bytes_per_round_mean": float((pr.bytes + pr.overhead).mean()),
                         "bytes_total": int((pr.bytes + pr.overhead).sum()), "rounds": len(pr)})
        for exp, k in [("sens-clients5", 5), ("main", 10), ("sens-clients20", 20), ("sens-clients50", 50)]:
            for seed in cfg["seeds"]["small"]:
                rd = newest(cfg, exp, ds, seed)
                if rd is not None:
                    pr = pd.read_csv(rd / "per_round.csv")
                    scale.append({"dataset": ds, "clients": k, "seed": seed, "round_total_s": pr[ROUND_PHASES].sum(axis=1).mean(),
                                  "rounds": len(pr), "label": "simulator timing"})
    r = pd.DataFrame(rounds)
    r.to_csv(res / "efficiency_rounds_per_seed.csv", index=False)
    r.drop(columns="seed").groupby("dataset").agg(["mean", "std"]).round(3).to_csv(res / "efficiency_rounds.csv")
    pd.DataFrame(comm).to_csv(res / "efficiency_comm.csv", index=False)
    s = pd.DataFrame(scale)
    if len(s):
        s.groupby(["dataset", "clients"]).round_total_s.agg(["mean", "std", "count"]).reset_index().to_csv(
            res / "efficiency_scaling.csv", index=False)
    q = pd.DataFrame(qgan, columns=["dataset", "seed", "time_s"])
    q.to_csv(res / "efficiency_qgan_per_node.csv", index=False)
    bb84, aes = privacy_timing_ms(cfg)
    if bb84 is not None:
        note = pd.DataFrame([{"component": "BB84 key derivation (manuscript reference ms)", "mean_ms": bb84},
                             {"component": "AES-256-GCM per update (manuscript reference ms)", "mean_ms": aes}])
        note.to_csv(res / "efficiency_protocol_privacy_timings.csv", index=False)
    print("from-runs tables written (bytes and overhead assertions passed)")


def latency(cfg, max_load):
    """Batch-1 latency on an idle machine."""
    load1 = os.getloadavg()[0]
    if load1 >= max_load:
        raise SystemExit(f"machine not idle (1-min load {load1:.1f} ≥ {max_load}); latency must run alone (I11 Phase 16)")
    torch.set_num_threads(1)
    e = cfg["efficiency"]
    rows = []
    from run_experiment import FRAMES, make_model  # noqa: E402
    for ds in ("unsw", "cicids"):
        rd = newest(cfg, "main", ds, 0)
        chain = Chain.load(rd / "chain.pkl")
        model = make_model(yaml.safe_load((rd / "config.yaml").read_text()), chain.k_, np.random.default_rng(0))
        model.load_state_dict(torch.load(rd / "best.pt"))
        model.eval()
        pred = np.load(rd / "predictions.npz")
        test = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interim"] / f"{FRAMES[ds][1]}.parquet")
        rows_df = test.iloc[pred["test_idx"][: e["warmup"] + e["timed"]]]
        X = chain.transform(rows_df)

        def timeit(fn, label):
            for i in range(e["warmup"]):
                fn(i)
            t = []
            for i in range(e["timed"]):
                t0 = time.perf_counter()
                fn(e["warmup"] + i)
                t.append((time.perf_counter() - t0) * 1e3)
            t = np.array(t)
            rows.append({"dataset": ds, "component": label, "mean_ms": t.mean(), "std_ms": t.std(ddof=1),
                         "p95_ms": np.percentile(t, 95), "n_timed": len(t),
                         "label": "simulator timing" if "circuit" in label or "pipeline" in label else "classical",
                         "load_1min_at_start": load1})
        with torch.no_grad():
            timeit(lambda i: chain.transform(rows_df.iloc[i:i + 1]), "PCA chain (1 row)")
            timeit(lambda i: model(X[i:i + 1]), "QNN circuit simulation (1 row)")
            timeit(lambda i: model(chain.transform(rows_df.iloc[i:i + 1])), "full pipeline (1 row)")
            Xb = chain.transform(test.iloc[pred["test_idx"][:1000]])
            t0 = time.perf_counter()
            model(Xb)
            rows.append({"dataset": ds, "component": "throughput (batch 1,000)",
                         "rows_per_s": 1000 / (time.perf_counter() - t0), "label": "simulator timing",
                         "load_1min_at_start": load1})
        rows.append({"dataset": ds, "component": "parameters", "value": model.n_params(), "label": ""})
    rows.append({"dataset": "all", "component": "peak RSS (MB)", "value": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    xai = PROJECT_ROOT / cfg["paths"]["results"] / "xai.csv"
    if xai.exists():
        x = pd.read_csv(xai)
        for _, r in x[(x.metric == "seconds_per_explanation") & (x.source == "seed0")].iterrows():
            rows.append({"dataset": r.dataset, "component": "KernelSHAP explanation (1 row)", "mean_ms": r.value * 1e3,
                         "label": "simulator timing (measured under load; see xai.csv)"})
    pd.DataFrame(rows).to_csv(PROJECT_ROOT / cfg["paths"]["results"] / "efficiency_latency.csv", index=False)
    print("latency table written")


def main():
    """--from-runs and/or --latency."""
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-runs", action="store_true")
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--max-load", type=float, default=2.0)
    args = ap.parse_args()
    cfg = load_defaults()
    if args.from_runs:
        from_runs(cfg)
    if args.latency:
        latency(cfg, args.max_load)


if __name__ == "__main__":
    main()
