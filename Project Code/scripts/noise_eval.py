"""Noise sweep with and without ZNE on the saved main FQIDS models (I11 Phase 12, S4 §11, E14, E29).

  .venv/bin/python scripts/noise_eval.py --dataset unsw --seed 0     # one (dataset, seed) → results/noise/
  .venv/bin/python scripts/noise_eval.py --merge                      # → results/noise.csv, results/noise_long.csv

For each main run (seeds ``seeds.small``): ``noise.eval_rows`` test rows stratified by label, one fixed draw with
``seeds.data_seed`` that is the same for every seed (manuscript 3.6 / 5.6: 18,000 flows), the run's own
chain and best.pt. Channel "table15" is the manuscript's model (Table 2 / Table 15): depolarising p after every gate
together with amplitude damping ``noise.table15.amplitude_damping`` and readout error ``noise.table15.readout``.
Each channel is also swept alone (others at 0): depolarizing p, amplitude damping γ, readout flip r.
Per level: exact ⟨Z₀⟩ at fold scales ``noise.fold_scales``; ``noise.shots`` shots sampled separately per scale;
unmitigated = scale 1; ZNE linear and Richardson. Readout noise is not amplified by folding, so its ZNE equals a
3-point average of the same channel (reported as it comes out). Also logged: the bias and mean absolute error of the
⟨Z⟩ estimate against the noise-free exact value, the mean shot variance of the estimator, circuit executions, time.
"""
import argparse
import glob
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.metrics import detection_metrics
from fqids.noise.zne import extrapolate, extrapolation_weights, qnn_expvals, readout, sample_shots
from fqids.preprocess import Chain

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_experiment import FRAMES, make_model  # noqa: E402

KEEP = ("accuracy", "f1_attack", "f1_macro", "mcc", "roc_auc", "recall", "fpr")


def stratified_rows(y, n, rng):
    """Positions of ``n`` rows drawn without replacement, class shares kept (rounded)."""
    pos = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        pos.append(rng.choice(idx, size=int(round(n * len(idx) / len(y))), replace=False))
    return np.sort(np.concatenate(pos))


def load_main(cfg, ds, seed):
    """(model, X, y, family) for the newest finished main run of (ds, seed), on the stratified eval rows."""
    runs = sorted(glob.glob(str(PROJECT_ROOT / cfg["paths"]["runs"] / f"main_{ds}_{seed}_*/metrics.json")))
    if not runs:
        raise SystemExit(f"no finished main run for {ds} seed {seed}")
    rd = PROJECT_ROOT / cfg["paths"]["runs"] / runs[-1].split("/")[-2]
    rcfg = yaml.safe_load((rd / "config.yaml").read_text())
    chain = Chain.load(rd / "chain.pkl")
    model = make_model(rcfg, chain.k_, np.random.default_rng(0))
    model.load_state_dict(torch.load(rd / "best.pt"))
    pred = np.load(rd / "predictions.npz")
    test = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interim"] / f"{FRAMES[ds][1]}.parquet")
    # one fixed subset per dataset, identical for every seed (manuscript 5.6): drawn with seeds.data_seed
    pos = stratified_rows(pred["y_true"], cfg["noise"]["eval_rows"], np.random.default_rng(cfg["seeds"]["data_seed"]))
    rows = pred["test_idx"][pos]
    return model, chain.transform(test.iloc[rows]), pred["y_true"][pos], pred["family"][pos], rd.name


def scores(model, z, y, fam, thr):
    """Detection metrics from ⟨Z⟩ through the model's own readout head."""
    a, c = model.a.item(), model.c.item()
    p = 1.0 / (1.0 + np.exp(-(a * z + c)))
    m = detection_metrics(y, p, fam, thr)
    return {k: m[k] for k in KEEP}


def sweep(cfg, ds, seed):
    """All rows for one (dataset, seed)."""
    nz, thr = cfg["noise"], cfg["metrics"]["threshold"]
    scales, shots = nz["fold_scales"], nz["shots"]
    model, X, y, fam, run = load_main(cfg, ds, seed)
    ideal = qnn_expvals(model, X, 1)
    levels = [("table15", p) for p in nz["depolarizing"]] + [("depolarizing", p) for p in nz["depolarizing"]] + \
             [("amplitude_damping", g) for g in nz["amplitude_damping"]] + [("readout", r) for r in nz["readout_flip"]]
    t15 = nz["table15"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 12]).generate_state(1)[0])  # shots stream
    out = [{"dataset": ds, "seed": seed, "run": run, "channel": "none", "level": 0.0, "method": "ideal_exact",
            "bias": 0.0, "mae": 0.0, "shot_var": 0.0, "executions": len(X), "time_s": 0.0,
            **scores(model, ideal, y, fam, thr)}]
    for ch, lv in levels:
        t = time.perf_counter()
        if ch == "table15":  # manuscript Table 2 / 15: depolarising p + amplitude damping γ after every gate, readout r
            exact = np.stack([readout(qnn_expvals(model, X, s, "combined", (lv, t15["amplitude_damping"])),
                                      t15["readout"]) for s in scales])
        elif ch == "readout":
            exact = np.stack([readout(ideal, lv)] * len(scales))
        elif lv == 0:
            exact = np.stack([ideal] * len(scales))
        else:
            exact = np.stack([qnn_expvals(model, X, s, ch, lv) for s in scales])
        est = np.stack([sample_shots(e, shots, rng) for e in exact])
        var = (1.0 - np.clip(exact, -1, 1) ** 2) / shots
        dt = time.perf_counter() - t
        cand = {"unmitigated": (est[0], var[0])}
        for meth in ("linear", "richardson"):
            w = extrapolation_weights(scales, meth)
            cand[f"zne_{meth}"] = (extrapolate(est, scales, meth), (w[:, None] ** 2 * var).sum(axis=0))
        for meth, (z, v) in cand.items():
            n_exec = len(X) * (1 if meth == "unmitigated" else len(scales))
            out.append({"dataset": ds, "seed": seed, "run": run, "channel": ch, "level": lv, "method": meth,
                        "bias": float(np.mean(z - ideal)), "mae": float(np.mean(np.abs(z - ideal))),
                        "shot_var": float(np.mean(v)), "executions": n_exec, "time_s": dt,
                        **scores(model, z, y, fam, thr)})
        print(f"{ds} seed {seed} {ch} {lv}: {dt:.1f}s", flush=True)
    return out


def merge(cfg):
    """Concatenate results/noise/*.csv → noise_long.csv, and the gate-6 view noise.csv."""
    res = PROJECT_ROOT / cfg["paths"]["results"]
    df = pd.concat([pd.read_csv(f) for f in sorted((res / "noise").glob("*.csv"))], ignore_index=True)
    df.to_csv(res / "noise_long.csv", index=False)
    key = ["dataset", "seed", "channel", "level"]
    un = df[df.method == "unmitigated"].set_index(key)["accuracy"].rename("acc_unmitigated")
    wide = []
    for meth in ("zne_linear", "zne_richardson"):
        z = df[df.method == meth].set_index(key)["accuracy"].rename("acc_zne")
        wide.append(pd.concat([un, z], axis=1).reset_index().assign(method=meth))
    pd.concat(wide).to_csv(res / "noise.csv", index=False)
    print(f"{len(df)} rows → {res / 'noise_long.csv'}")


def main():
    """One (dataset, seed) sweep, or --merge."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["unsw", "cicids"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    cfg = load_defaults()
    if args.merge:
        return merge(cfg)
    out = PROJECT_ROOT / cfg["paths"]["results"] / "noise"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sweep(cfg, args.dataset, args.seed)).to_csv(out / f"{args.dataset}_{args.seed}.csv", index=False)


if __name__ == "__main__":
    main()
