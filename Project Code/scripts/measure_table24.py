"""Measured rows of manuscript Table 24 (simulator measurements; run on an otherwise idle machine).

  .venv/bin/python scripts/measure_table24.py [--seeds 0,1,2] [--nodes 5,10,20] [--datasets unsw,cicids] [--out-tag X]
  → results/table24_measured{X}.csv (one row per measurement) and results/table24_summary{X}.csv

Every stage runs in its own fresh Python process, so the peak resident memory (VmHWM) is that of the stage alone
(including the Python / torch / PennyLane runtime, which dominates):
  qgan   one IID partition into 10 nodes of the 18,000 fit rows; each node trains its generator once
         (Section 3.3 settings) → wall-clock seconds per node; peak memory of QGAN training.
  round  the federated main configuration (Table 2, no DP, QKD on) with N nodes holding the same 18,000 rows
         (total data fixed), QGAN preparation, then ``rounds`` federated rounds → mean seconds per round
         (local training + BB84/AES-GCM + aggregation; the one-off QGAN time and validation are excluded, as in
         efficiency_eval.py) and the local-training seconds per round; peak memory of the federated process.
  zne    ZNE inference (Section 3.6: depolarising p = 0.02 after every gate, scales 1, 3, 5, default.mixed) of an
         untrained QNN on ``zne_rows`` validation rows; time and memory do not depend on the weights.
Threads: OMP_NUM_THREADS = 4 per process, as in the experiment queue. The machine load is recorded.
"""
import argparse
import copy
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
ROUND_PHASES = ["time_train_s", "time_qkd_s", "time_encrypt_s", "time_aggregate_s"]


def peak_mb():
    """Peak resident memory of this process image (VmHWM). Unlike ``ru_maxrss``, VmHWM is reset by execve, so a child
    does not inherit its parent's high-water mark (Linux keeps ru_maxrss across execve)."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class _K:
    """Stand-in for the chain inside a stage process: only ``k_`` is needed."""

    def __init__(self, k):
        self.k_ = int(k)


def cache_path(ds):
    return Path(tempfile.gettempdir()) / f"fqids_table24_{ds}.npz"


def write_cache(ds):
    """Transform the fit / validation rows once (outside the measured stages) and save them."""
    from fqids.config import load_defaults
    from run_experiment import FRAMES
    from fqids.preprocess import Chain
    cfg = load_defaults()
    train = pd.read_parquet(ROOT / cfg["paths"]["interim"] / f"{FRAMES[ds][0]}.parquet")
    sp = {n: np.load(ROOT / cfg["paths"]["splits"] / f"{ds}_{n}.npy") for n in ("train_sub", "val")}
    chain = Chain.load(ROOT / cfg["paths"]["processed"] / f"{ds}_chain.pkl")
    np.savez(cache_path(ds), X=chain.transform(train.iloc[sp["train_sub"]]), y=train["y"].to_numpy()[sp["train_sub"]],
             Xv=chain.transform(train.iloc[sp["val"]]), yv=train["y"].to_numpy()[sp["val"]], k=chain.k_)


def setup(ds, overrides):
    """Resolved main config (no test evaluation) and the cached transformed fit / validation rows.

    Data loading and the PCA chain run once in ``write_cache``, so a stage's peak memory is the stage itself
    plus the Python / torch / PennyLane runtime (loading the 2.5 M-row CICIDS2017 table alone takes ≈ 3 GB)."""
    from fqids.config import load_defaults
    from run_experiment import apply_overrides, resolve_run
    cfg, _ = apply_overrides(load_defaults(), overrides + ["run.eval_test=false"])
    cfg = resolve_run(cfg, ds, False)
    c = np.load(cache_path(ds))
    return cfg, _K(c["k"]), c["X"], c["y"], c["Xv"], c["yv"]


def stage_qgan(ds, seed):
    from fqids.partition import partition
    from fqids.resample.qgan import qgan_resample
    cfg, _, X, y, _, _ = setup(ds, [])
    rng = np.random.default_rng(seed)
    out = []
    for i, p in enumerate(partition(y, "iid", 10, rng)):
        t0 = time.perf_counter()
        *_, log = qgan_resample(X[p], y[p], cfg["run"]["ratio"], rng)
        out.append({"node": i, "status": log["status"], "n_synthetic": log["n_synthetic"],
                    "seconds": time.perf_counter() - t0})
    return {"nodes": out}


def stage_round(ds, seed, n_nodes, rounds):
    from fqids.fl.server import run_federated
    from run_experiment import build_clients, make_model
    cfg, chain, X, y, Xv, yv = setup(ds, [f"fl.clients={n_nodes}", f"run.max_rounds={rounds}"])
    init_rng, data_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    model = make_model(cfg, chain.k_, init_rng)
    with tempfile.TemporaryDirectory() as d:
        clients = build_clients(cfg, X, y, model, data_rng, Path(d))
        run_federated(cfg, clients, Xv, yv, Path(d), seed)
        pr = pd.read_csv(Path(d) / "per_round.csv")
    return {"round_s": float(pr[ROUND_PHASES].sum(axis=1).mean()), "train_s": float(pr["time_train_s"].mean()),
            "qkd_aes_s": float((pr["time_qkd_s"] + pr["time_encrypt_s"]).mean()), "rounds": len(pr),
            "n_params": model.n_params(), "rows_per_node": int(len(y) // n_nodes)}


def stage_zne(ds, rows):
    import torch
    from fqids.models.qnn import QNN
    from fqids.noise.zne import qnn_expvals
    from fqids.config import load_defaults
    cfg, chain, _, _, Xv, _ = setup(ds, [])
    model = QNN(chain.k_, rng=np.random.default_rng(0))
    p = 0.02
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in load_defaults()["noise"]["fold_scales"]:
            qnn_expvals(model, Xv[:rows], s, "depolarizing", p)
    return {"seconds": time.perf_counter() - t0, "rows": rows, "p": p}


def child(args):
    """Run one stage in this process and print one JSON line."""
    t0 = time.perf_counter()
    if args.stage == "cache":
        return write_cache(args.dataset)
    if args.stage == "qgan":
        res = stage_qgan(args.dataset, args.seed)
    elif args.stage == "round":
        res = stage_round(args.dataset, args.seed, args.n_nodes, args.rounds)
    else:
        res = stage_zne(args.dataset, args.zne_rows)
    print("RESULT " + json.dumps({**res, "peak_rss_mb": peak_mb(), "process_s": time.perf_counter() - t0}), flush=True)


def spawn(stage, ds, **kw):
    cmd = [sys.executable, __file__, "--child", stage, "--datasets", ds] + sum(([f"--{k.replace('_', '-')}", str(v)] for k, v in kw.items()), [])
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": str(ROOT / "src")}
    load = os.getloadavg()[0]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout
    line = [l for l in out.splitlines() if l.startswith("RESULT ")][-1]
    res = json.loads(line[7:])
    print(stage, ds, kw, {k: v for k, v in res.items() if k != "nodes"}, flush=True)
    return {**res, "stage": stage, "dataset": ds, "load_1min_at_start": load, **kw}


def summarise(rows, res, tag=""):
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        q = [n["seconds"] for r in rows if r["stage"] == "qgan" and r["dataset"] == ds for n in r["nodes"]
             if n["status"] == "resampled"]
        rr = [r for r in rows if r["stage"] == "round" and r["dataset"] == ds]
        tr10 = [r["train_s"] for r in rr if r["n_nodes"] == 10]
        out.append({"dataset": ds, "quantity": "QGAN training wall-clock per node (s)", "mean": np.mean(q),
                    "sd": np.std(q, ddof=1), "n": len(q)})
        out.append({"dataset": ds, "quantity": "QGAN time / local-training time per round, N = 10 (%)",
                    "mean": 100 * np.mean(q) * 10 / np.mean(tr10) if tr10 else None, "sd": None, "n": len(q)})
        for st, lab in (("round", "federated round"), ("qgan", "QGAN training"), ("zne", "ZNE inference")):
            m = [r["peak_rss_mb"] for r in rows if r["stage"] == st and r["dataset"] == ds]
            out.append({"dataset": ds, "quantity": f"Peak process memory, {lab} (MB)", "mean": max(m) if m else None,
                        "sd": None, "n": len(m)})
        for n in sorted({r["n_nodes"] for r in rr}):
            v = [r["round_s"] for r in rr if r["n_nodes"] == n]
            out.append({"dataset": ds, "quantity": f"Seconds per round, N = {n} (total data fixed)", "mean": np.mean(v),
                        "sd": np.std(v, ddof=1) if len(v) > 1 else None, "n": len(v)})
    from fqids.config import load_defaults
    from fqids.paper_targets_ref import privacy_timing_ms
    bb84, aes = privacy_timing_ms(load_defaults())
    if bb84 is not None:
        out.append({"dataset": "all", "quantity": "BB84 key derivation per node (manuscript reference ms)",
                    "mean": bb84, "sd": None, "n": 1})
        out.append({"dataset": "all", "quantity": "AES-256-GCM per update (manuscript reference ms)",
                    "mean": aes, "sd": None, "n": 1})
    s = pd.DataFrame(out)
    s.to_csv(res / f"table24_summary{tag}.csv", index=False)
    print(s.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", choices=["cache", "qgan", "round", "zne"], dest="stage")
    ap.add_argument("--datasets", default="unsw,cicids")
    ap.add_argument("--dataset")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nodes", default="5,10,20")
    ap.add_argument("--n-nodes", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--zne-rows", type=int, default=1000)
    ap.add_argument("--out-tag", default="", help="suffix for the output files (e.g. _memory)")
    args = ap.parse_args()
    if args.stage:
        args.dataset = args.datasets
        return child(args)
    res = ROOT / "results"
    rows = []
    seeds = [int(s) for s in args.seeds.split(",")]
    for ds in args.datasets.split(","):
        # the cache is built in its own process so this parent stays small (children would otherwise start from it)
        subprocess.run([sys.executable, __file__, "--child", "cache", "--datasets", ds], check=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        rows.append(spawn("zne", ds, zne_rows=args.zne_rows))
        for s in seeds:
            rows.append(spawn("qgan", ds, seed=s))
        for n in [int(x) for x in args.nodes.split(",")]:
            for s in seeds:
                rows.append(spawn("round", ds, seed=s, n_nodes=n, rounds=args.rounds))
        flat = [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]
        pd.DataFrame(flat).to_csv(res / f"table24_measured{args.out_tag}.csv", index=False)
    summarise(rows, res, args.out_tag)


if __name__ == "__main__":
    main()
