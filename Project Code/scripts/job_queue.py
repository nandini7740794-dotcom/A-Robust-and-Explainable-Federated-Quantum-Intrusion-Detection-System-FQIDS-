"""Run a jobs.csv in parallel (I11 step 9.6; named job_queue.py because scripts/queue.py would shadow the stdlib queue module).

  .venv/bin/python scripts/job_queue.py jobs.csv [--parallel 5] [--blocks 1,2] [--order 5,11,12] [--dry-run]

Each job runs scripts/run_experiment.py with OMP_NUM_THREADS=4. Jobs whose run folder
(runs/{exp}_{dataset}_{seed}_*) already holds metrics.json are skipped. Jobs whose
``requires`` column is non-empty are skipped (the runner feature is missing). Failures
are appended to logs/queue_failures.csv and do not stop the queue. Jobs already running
(a run_experiment.py process with the same exp/dataset/seed) are skipped, so a queue can be
restarted while jobs from an earlier queue still run (they count toward --parallel).
--min-free-gb holds new jobs back while memory is short. --order runs the listed blocks first,
in that order (S4 §21 tiers: must-have before supplementary before "if time allows").
"""
import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
import time

import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults

RUNNER = PROJECT_ROOT / "scripts" / "run_experiment.py"


def is_done(runs_dir, row):
    """True if a run folder for this job already has metrics.json."""
    return any(runs_dir.glob(f"{row['exp']}_{row['dataset']}_{row['seed']}_*/metrics.json"))


def command(row):
    """The runner command line for one job row."""
    cmd = [sys.executable, str(RUNNER), "--exp", row["exp"], "--dataset", row["dataset"], "--seed", str(row["seed"])]
    sets = row["sets"] if isinstance(row["sets"], str) else ""
    for s in filter(None, sets.split(";")):
        cmd += ["--set", s]
    return cmd


def running_keys(ps_lines=None):
    """(exp, dataset, seed) of every run_experiment.py process now running."""
    if ps_lines is None:
        ps_lines = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    keys = set()
    for line in ps_lines:
        a = line.split()
        if "run_experiment.py" in line and all(f in a for f in ("--exp", "--dataset", "--seed")):
            keys.add((a[a.index("--exp") + 1], a[a.index("--dataset") + 1], a[a.index("--seed") + 1]))
    return keys


def order_blocks(df, order):
    """Stable-sort rows so the blocks in ``order`` come first, in that order; others keep their place after."""
    rank = {b: i for i, b in enumerate(order)}
    return df.assign(_r=df["block"].map(lambda b: rank.get(b, len(order)))).sort_values(
        "_r", kind="stable").drop(columns="_r")


def pending(df, runs_dir, running=frozenset()):
    """Rows to run now: not done, not already running, and no missing runner feature."""
    req = df["requires"].fillna("")
    busy = df.apply(lambda r: (r["exp"], r["dataset"], str(r["seed"])) in running, axis=1)
    return df[(req == "") & ~busy & ~df.apply(lambda r: is_done(runs_dir, r), axis=1)]


def log_failure(row, code):
    """Append a failure record to logs/queue_failures.csv."""
    path = PROJECT_ROOT / "logs" / "queue_failures.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "job_id", "exp", "dataset", "seed", "exit_code"])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), row["job_id"], row["exp"], row["dataset"], row["seed"], code])


def mem_available_gb():
    """MemAvailable from /proc/meminfo, in GB."""
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def _key(row):
    return (row["exp"], row["dataset"], str(row["seed"]))


def run_queue(todo, parallel, runs_dir=None, min_free_gb=0.0, live=running_keys, free=mem_available_gb,
              settle=60, poll=5):
    """Run the rows with at most ``parallel`` run_experiment processes alive in total; return the failure count.

    Processes started elsewhere (e.g. by an earlier queue) count toward ``parallel``, and a row that is already
    running or finished when its turn comes is skipped, so the queue can be restarted at any time. A new job is
    started only if at least ``min_free_gb`` GB of memory are available, and at most one per ``settle`` seconds
    while that guard is on (a new run needs a minute to load its data).
    """
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    logs = PROJECT_ROOT / "logs" / "queue"
    logs.mkdir(parents=True, exist_ok=True)
    queue, running, failures, last = list(todo.to_dict("records")), {}, 0, -float("inf")
    while queue or running:
        busy = live()
        external = len(busy - {_key(r) for r in running.values()})
        while queue and len(running) + external < parallel:
            if min_free_gb and (time.monotonic() - last < settle or free() < min_free_gb):
                break
            row = queue.pop(0)
            if _key(row) in busy or (runs_dir is not None and is_done(runs_dir, row)):
                continue
            fh = open(logs / f"job{row['job_id']}.log", "w")
            running[subprocess.Popen(command(row), cwd=PROJECT_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)] = row
            last = time.monotonic()
        for p in [p for p in running if p.poll() is not None]:
            row = running.pop(p)
            if p.returncode != 0:
                failures += 1
                log_failure(row, p.returncode)
        if queue or running:
            time.sleep(poll)
    return failures


def main():
    """Parse arguments and run the queue."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--blocks", default="")
    ap.add_argument("--order", default="", help="blocks to run first, in this order")
    ap.add_argument("--min-free-gb", type=float, default=0.0, help="start a job only with this much memory free")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(PROJECT_ROOT / args.jobs, keep_default_na=False)
    if args.blocks:
        df = df[df["block"].isin([int(b) for b in args.blocks.split(",")])]
    if args.order:
        df = order_blocks(df, [int(b) for b in args.order.split(",")])
    runs_dir = PROJECT_ROOT / load_defaults()["paths"]["runs"]
    todo = pending(df, runs_dir, running_keys())
    print(f"{len(todo)} of {len(df)} jobs to run")
    if args.dry_run:
        print(todo[["job_id", "exp", "dataset", "seed", "sets"]].to_string(index=False))
        return
    print(f"failures: {run_queue(todo, args.parallel, runs_dir, args.min_free_gb)}")


if __name__ == "__main__":
    main()
