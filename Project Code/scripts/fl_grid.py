"""Federated tuning grid (I11 step 9.4, S2 §5).

  .venv/bin/python scripts/fl_grid.py --dataset unsw|cicids [--parallel 5] [--model qnn|mlp_matched]

Uses the batch and ratio chosen in step 9.3 (results/tuning/{model}_{ds}_best.json); seed
``seeds.main[0]``; the main config otherwise (partition, QGAN, QKD).
  stage 1: lr × local_epochs from ``fl_grid`` without DP → pick the lowest best val loss;
  stage 2: clip_mult ∈ ``fl_grid.clip_mult`` at the chosen lr and E with ε = main.epsilon → pick.
Tuning runs never score the test set (``run.eval_test=false``).
Writes results/tuning/fl_best_{ds}.json for the QNN, fl_best_{model}_{ds}.json otherwise
(and the run folders under runs/; the matched MLP's experiment names start with ``mlp-``).
"""
import argparse
import json
import os
import subprocess
import sys

from fqids.config import PROJECT_ROOT, load_defaults

RUNNER = PROJECT_ROOT / "scripts" / "run_experiment.py"


def job_args(ds, seed, exp, values):
    """Command line for one tuning run with explicit training values."""
    sets = [f"run.{k}={v}" for k, v in values.items()] + ["run.eval_test=false"]
    cmd = [sys.executable, str(RUNNER), "--exp", exp, "--dataset", ds, "--seed", str(seed)]
    for s in sets:
        cmd += ["--set", s]
    return cmd


def run_jobs(cmds, parallel, log_dir):
    """Run commands, at most ``parallel`` at a time (OMP_NUM_THREADS=4); fail if any fails."""
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    log_dir.mkdir(parents=True, exist_ok=True)
    running, done = [], 0
    for i, cmd in enumerate(cmds):
        if len(running) >= parallel:
            p = running.pop(0)
            if p.wait() != 0:
                raise SystemExit(f"job failed: {p.args}")
        log = open(log_dir / f"job{i}.log", "w")
        running.append(subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
    for p in running:
        if p.wait() != 0:
            raise SystemExit(f"job failed: {p.args}")


def latest_metrics(cfg, exp, ds, seed):
    """metrics.json of the newest run folder for (exp, ds, seed)."""
    runs = sorted((PROJECT_ROOT / cfg["paths"]["runs"]).glob(f"{exp}_{ds}_{seed}_*"))
    if not runs:
        raise SystemExit(f"no run folder for {exp}_{ds}_{seed}")
    return json.loads((runs[-1] / "metrics.json").read_text())


def stage(cfg, ds, seed, jobs, parallel, name):
    """Run a list of (exp, values) jobs; return rows with their best val loss."""
    run_jobs([job_args(ds, seed, exp, v) for exp, v in jobs], parallel,
             PROJECT_ROOT / "logs" / f"fl_grid_{ds}_{name}")
    return [{**v, "exp": exp, "best_val_loss": latest_metrics(cfg, exp, ds, seed)["best_val_loss"]}
            for exp, v in jobs]


def main():
    """Run both stages and write fl_best_{ds}.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["unsw", "cicids"])
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--model", default="qnn", choices=["qnn", "mlp_matched"])
    args = ap.parse_args()
    cfg, ds = load_defaults(), args.dataset
    tag, prefix = ("", "") if args.model == "qnn" else (f"{args.model}_", "mlp-")
    seed, grid = cfg["seeds"]["main"][0], cfg["fl_grid"]
    tuned = json.loads((PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"{args.model}_{ds}_best.json").read_text())
    base = {"batch": tuned["batch"], "ratio": tuned["ratio"], **({} if args.model == "qnn" else {"model": args.model})}
    neutral_clip = grid["clip_mult"][len(grid["clip_mult"]) // 2]   # unused without DP
    s1 = [(f"{prefix}flgrid1-lr{lr}-E{e}", {**base, "lr": lr, "local_epochs": e, "clip_mult": neutral_clip, "epsilon": "null"})
          for lr in grid["lr"] for e in grid["local_epochs"]]
    rows1 = stage(cfg, ds, seed, s1, args.parallel, f"{tag}stage1")
    b1 = min(rows1, key=lambda r: r["best_val_loss"])
    s2 = [(f"{prefix}flgrid2-C{c}", {**base, "lr": b1["lr"], "local_epochs": b1["local_epochs"], "clip_mult": c,
                             "epsilon": cfg["main"]["epsilon"]}) for c in grid["clip_mult"]]
    rows2 = stage(cfg, ds, seed, s2, args.parallel, f"{tag}stage2")
    b2 = min(rows2, key=lambda r: r["best_val_loss"])
    out = {"lr": b1["lr"], "local_epochs": b1["local_epochs"], "clip_mult": b2["clip_mult"],
           "batch": base["batch"], "ratio": base["ratio"], "stage1": rows1, "stage2": rows2}
    path = PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"fl_best_{tag}{ds}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("lr", "local_epochs", "clip_mult", "batch", "ratio")}))


if __name__ == "__main__":
    main()
