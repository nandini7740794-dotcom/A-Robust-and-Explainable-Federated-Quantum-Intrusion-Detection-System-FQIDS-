"""Explainability for FQIDS (I11 Phase 15, S4 §16, E10, E20) → results/xai/.

  .venv/bin/python scripts/shap_eval.py --tasks                 # print every task (for xargs)
  .venv/bin/python scripts/shap_eval.py --run DS SOURCE CHUNK   # one task → results/xai/raw/DS_SOURCE_CHUNK.npz
  .venv/bin/python scripts/shap_eval.py --metrics               # → results/xai.csv, results/xai_features.csv

Explained rows: ``xai.n_explain`` label-stratified test rows drawn once from ``seeds.data_seed`` (the same rows for
every model). Background: ``xai.background`` train_sub rows (same draw). KernelSHAP in PCA (angle) space with
``nsamples`` = ``xai.nsamples``; explained output = P(attack). SOURCE:
  seed{n}   main FQIDS run, seed n (seeds.main)       fold{i}  CV fold model i of the tuned QNN (E20)
  noise     seed 0 on inputs + N(0, noise_frac) in the standardized space (stability under small noise)
  adv       seed 0 on PGD (ε = max attack.eps) inputs after the validity projection (robustness)
  pipeline  seed 0, KernelSHAP over the standardized encoded features on ``xai.pipeline_check_rows`` rows (check)
KernelExplainer samples coalitions with numpy's global RNG; this script seeds it per task (library code does not).
"""
import argparse
import glob
import sys
import time
import zlib

import numpy as np
import pandas as pd
import shap
import torch
import yaml

from fqids.attacks.gradient import ChainTorch, pgd, project
from fqids.config import PROJECT_ROOT, load_defaults
from fqids.models.qnn import QNN
from fqids.preprocess import Chain

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from noise_eval import stratified_rows  # noqa: E402
from run_experiment import FRAMES, make_model  # noqa: E402

CHUNK = 100
PIPE_CHUNK = 10


def frames(cfg, ds):
    """(train frame, test frame)."""
    it = PROJECT_ROOT / cfg["paths"]["interim"]
    tr, te = FRAMES[ds]
    train = pd.read_parquet(it / f"{tr}.parquet")
    return train, (train if te == tr else pd.read_parquet(it / f"{te}.parquet"))


def rows_and_background(cfg, ds):
    """(explained test row indices, their labels, background train row indices): one draw per dataset."""
    rng = np.random.default_rng(cfg["seeds"]["data_seed"])
    sp = PROJECT_ROOT / cfg["paths"]["splits"]
    test_idx, train_sub = np.load(sp / f"{ds}_test.npy"), np.load(sp / f"{ds}_train_sub.npy")
    _, test = frames(cfg, ds)
    y = test["y"].to_numpy()[test_idx]
    pos = stratified_rows(y, cfg["xai"]["n_explain"], rng)
    bg = np.sort(rng.choice(train_sub, cfg["xai"]["background"], replace=False))
    return test_idx[pos], y[pos], bg


def load_source(cfg, ds, source):
    """(model, chain) for a SOURCE name."""
    if source.startswith("fold"):
        i = int(source[4:])
        chain = Chain.load(PROJECT_ROOT / cfg["paths"]["processed"] / f"{ds}_cv{i}_chain.pkl")
        model = QNN(chain.k_, rng=np.random.default_rng(0))
        model.load_state_dict(torch.load(PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"qnn_{ds}_best_folds" / f"fold{i}.pt"))
        return model.eval(), chain
    seed = int(source[4:]) if source.startswith("seed") else 0
    runs = sorted(glob.glob(str(PROJECT_ROOT / cfg["paths"]["runs"] / f"main_{ds}_{seed}_*/metrics.json")))
    rd = PROJECT_ROOT / cfg["paths"]["runs"] / runs[-1].split("/")[-2]
    chain = Chain.load(rd / "chain.pkl")
    model = make_model(yaml.safe_load((rd / "config.yaml").read_text()), chain.k_, np.random.default_rng(0))
    model.load_state_dict(torch.load(rd / "best.pt"))
    return model.eval(), chain


def cached_rows(cfg, ds):
    """(explained test rows, labels, background train rows) as small DataFrames, cached in results/xai/.

    Each task would otherwise load the full cleaned frame (CICIDS: 2.5 M rows, 1–2 GB per process); 14 parallel
    tasks exhausted the 45 GB machine on 2026-11-22 (kernel OOM + systemd-oomd killed the tmux session)."""
    path = PROJECT_ROOT / cfg["paths"]["results"] / "xai" / f"rows_{ds}.pkl"
    if not path.exists():
        train, test = frames(cfg, ds)
        rows, y, bg_rows = rows_and_background(cfg, ds)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"test": test.iloc[rows], "y": y, "bg": train.iloc[bg_rows]}, path)
    d = pd.read_pickle(path)
    return d["test"], d["y"], d["bg"]


def task_inputs(cfg, ds, source):
    """(f, X to explain, background) in the space SHAP runs in, for every explained row."""
    model, chain = load_source(cfg, ds, source)
    ct = ChainTorch(chain)
    test_rows, y, bg_frame = cached_rows(cfg, ds)
    s = ct.standardized(test_rows)
    s_bg = ct.standardized(bg_frame)

    def f_std(S):
        with torch.no_grad():
            return model(ct.angles(torch.as_tensor(S, dtype=torch.float64))).numpy()
    if source == "pipeline":
        n = cfg["xai"]["pipeline_check_rows"]
        return f_std, s[:n], s_bg
    if source == "noise":
        rng = np.random.default_rng(cfg["seeds"]["data_seed"] + 1)
        s = s + rng.normal(0, cfg["xai"]["noise_frac"], size=s.shape) * ct.mask.numpy()
    elif source == "adv":
        a = cfg["attack"]
        s = project(ct, pgd(model, ct, s, y.astype(float), max(a["eps"]), a["pgd_steps"],
                            np.random.default_rng(cfg["seeds"]["data_seed"] + 2), a["restarts"]))

    def f_ang(A):
        with torch.no_grad():
            return model(torch.as_tensor(A, dtype=torch.float64)).numpy()
    to_ang = lambda S: ct.angles(torch.as_tensor(S, dtype=torch.float64)).numpy()  # noqa: E731
    return f_ang, to_ang(s), to_ang(s_bg)


def tasks(cfg):
    """Every (ds, source, chunk) task."""
    out = []
    for ds in ("unsw", "cicids"):
        seeds = [f"seed{s}" for s in cfg["seeds"]["main"]]  # priority order: seed 0 and checks first, extra seeds last
        srcs = seeds[:1] + ["noise", "adv"] + [f"fold{i}" for i in range(5)] + seeds[1:]
        n_chunks = -(-cfg["xai"]["n_explain"] // CHUNK)
        pipe = [(ds, "pipeline", c) for c in range(-(-cfg["xai"]["pipeline_check_rows"] // PIPE_CHUNK))]
        out.append([(ds, s, c) for s in srcs[:3] for c in range(n_chunks)] + pipe +
                   [(ds, s, c) for s in srcs[3:] for c in range(n_chunks)])
    return [t for pair in zip(*out) for t in pair]  # interleave the two datasets, keeping each one's order


def run_task(cfg, ds, source, chunk):
    """Explain one chunk of rows; write raw/DS_SOURCE_CHUNK.npz."""
    f, X, bg = task_inputs(cfg, ds, source)
    size = PIPE_CHUNK if source == "pipeline" else CHUNK
    part = np.arange(len(X))[chunk * size:(chunk + 1) * size]
    np.random.seed(zlib.crc32(f"{ds}|{source}|{chunk}".encode()))  # shap's coalition sampling uses the global RNG
    ex = shap.KernelExplainer(f, bg)
    t = time.perf_counter()
    phi = np.asarray(ex.shap_values(X[part], nsamples=cfg["xai"]["nsamples"], silent=True))
    secs = (time.perf_counter() - t) / len(part)
    out = PROJECT_ROOT / cfg["paths"]["results"] / "xai" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{ds}_{source}_{chunk}.npz", phi=phi, base=float(ex.expected_value), fx=f(X[part]),
             part=part, secs=secs, X=X[part])
    print(f"{ds} {source} {chunk}: {len(part)} rows, {secs:.1f} s/row", flush=True)


def main():
    """--tasks, --run, or --metrics (in xai_report.py)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", action="store_true")
    ap.add_argument("--run", nargs=3, metavar=("DS", "SOURCE", "CHUNK"))
    ap.add_argument("--prep", action="store_true", help="write the small row caches (run once, before --run)")
    args = ap.parse_args()
    cfg = load_defaults()
    if args.prep:
        for ds in ("unsw", "cicids"):
            cached_rows(cfg, ds)
    elif args.tasks:
        for t in tasks(cfg):
            print(*t)
    elif args.run:
        run_task(cfg, args.run[0], args.run[1], int(args.run[2]))


if __name__ == "__main__":
    main()
