"""Membership-inference evaluation (I11 Phase 14, S4 §15, E24) → results/mia.csv.

  .venv/bin/python scripts/mia_eval.py [--datasets unsw,cicids]

Targets per dataset (seeds 0–4): no DP = main (abl-nodp while main had ε = 1); ε = dp-eps{ε}; centralized = abl-central.
Shadows: mia-{target}-sh{i} (seed mia.shadow_seed), each with its own chain (I1 F12).
Members / non-members / shadow chunks come from fqids.privacy.mia.mia_rows (same draw as the shadow runs).
Each model is rebuilt from its run's config.yaml and best.pt; features go through that run's own chain.pkl.
Columns: dataset, target, epsilon, dp, seed, attack (loss | shadow), auc, advantage, tpr_at_1fpr.
Read-only on runs/; safe to rerun.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.preprocess import Chain
from fqids.privacy.mia import mia_rows
from fqids.privacy.mia_attack import attack_metrics, fit_shadow_attack, loss_scores, out_rows, sorted_vector

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_experiment import FRAMES, make_model, predict  # noqa: E402


def newest_run(runs_dir, exp, ds, seed):
    """Newest finished run folder for (exp, ds, seed), or None."""
    done = sorted(p.parent for p in runs_dir.glob(f"{exp}_{ds}_{seed}_*/metrics.json"))
    return done[-1] if done else None


def scorer(run_dir, frame):
    """Function rows → P(attack) for the model saved in ``run_dir`` (its own chain and config)."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    chain = Chain.load(run_dir / "chain.pkl")
    model = make_model(cfg, chain.k_, np.random.default_rng(0))  # init is overwritten by best.pt
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    model.eval()
    return lambda rows: predict(model, chain.transform(frame.iloc[rows]))


def targets(cfg):
    """(target name, exp name of the target runs, epsilon or None)."""
    out = [("nodp", "abl-nodp" if cfg["main"]["epsilon"] is not None else "main", None)]
    for e in cfg["dp"]["epsilons"]:
        out.append((f"eps{e:g}", "main" if e == cfg["main"]["epsilon"] else f"dp-eps{e:g}", e))
    return out + [("central", "abl-central", None)]


def evaluate_dataset(cfg, ds, runs_dir, splits_dir):
    """All MIA rows for one dataset."""
    frame = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interim"] / f"{FRAMES[ds][0]}.parquet")
    y_all = frame["y"].to_numpy()
    mia = cfg["mia"]
    rows = mia_rows(np.load(splits_dir / f"{ds}_train_sub.npy"), np.load(splits_dir / f"{ds}_unused.npy"),
                    mia["n_eval"], mia["shadows"], mia["shadow_seed"])
    mem, non = rows["members"], rows["nonmembers"]
    eval_rows, is_member = np.r_[mem, non], np.r_[np.ones(len(mem)), np.zeros(len(non))]
    out = []
    for name, exp, eps in targets(cfg):
        shadows = [newest_run(runs_dir, f"mia-{name}-sh{i}", ds, mia["shadow_seed"]) for i in range(mia["shadows"])]
        attack = None
        if all(shadows):
            rng = np.random.default_rng(mia["shadow_seed"])
            p_in, p_out = [], []
            for i, sd in enumerate(shadows):
                f, chunk = scorer(sd, frame), rows["chunks"][i]
                p_in.append(f(chunk))
                p_out.append(f(out_rows(rows["chunks"], i, len(chunk), rng)))
            attack = fit_shadow_attack(p_in, p_out)
        for seed in cfg["seeds"]["small"]:
            td = newest_run(runs_dir, exp, ds, seed)
            if td is None:
                continue
            p = scorer(td, frame)(eval_rows)
            base = {"dataset": ds, "target": name, "epsilon": eps, "dp": eps is not None, "seed": seed,
                    "target_run": td.name, "n_members": len(mem), "n_nonmembers": len(non)}
            out.append({**base, "attack": "loss", **attack_metrics(loss_scores(y_all[eval_rows], p), is_member)})
            if attack is not None:
                out.append({**base, "attack": "shadow",
                            **attack_metrics(attack.predict_proba(sorted_vector(p))[:, 1], is_member)})
        print(f"{ds} {name}: {sum(r['target'] == name for r in out)} rows", flush=True)
    return out


def main():
    """Write results/mia.csv."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="unsw,cicids")
    args = ap.parse_args()
    cfg = load_defaults()
    runs_dir, splits_dir = PROJECT_ROOT / cfg["paths"]["runs"], PROJECT_ROOT / cfg["paths"]["splits"]
    rows = [r for ds in args.datasets.split(",") for r in evaluate_dataset(cfg, ds, runs_dir, splits_dir)]
    path = PROJECT_ROOT / cfg["paths"]["results"] / "mia.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"{len(rows)} rows → {path}")


if __name__ == "__main__":
    main()
