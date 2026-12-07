"""Fit and save every preprocessing chain (I11 step 3.2, S4 §6).

Per dataset (unsw, unsw42, cicids, cicids_day), all fitted on train_sub rows only:
  {ds}_chain.pkl              - main chain (k = preprocess.pca_k_fixed[ds], else preprocess.pca_var)
  {ds}_cv{f}_chain.pkl        - one per CV fold, fitted on train_sub minus that fold's held-out part
  {ds}_k{k}_chain.pkl         - sensitivity k in sensitivity.pca_k
  {ds}_zd_{family}_chain.pkl  - unsw / cicids only: train_sub with the zero-day family removed
Writes data/processed/*.pkl, results/pca_k.json and results/pca_variance_curve.csv.
Run from the project root: .venv/bin/python scripts/fit_chains.py
"""
import argparse
import json

import numpy as np
import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.preprocess import Chain
from fqids.splits import DATASETS

FRAMES = {"unsw": "unsw34_train", "unsw42": "unsw42_train",
          "cicids": "cicids_clean", "cicids_day": "cicids_clean"}


def load_split(cfg, ds, name):
    """Load ``splits/{ds}_{name}.npy``."""
    return np.load(PROJECT_ROOT / cfg["paths"]["splits"] / f"{ds}_{name}.npy")


def chain_jobs(cfg, ds, family):
    """Yield (chain name, fit indices, n_components) for every chain of dataset ``ds``."""
    train_sub = load_split(cfg, ds, "train_sub")
    k_main = cfg["preprocess"].get("pca_k_fixed", {}).get(ds)  # manuscript Table 2 k (None = pca_var rule)
    yield f"{ds}_chain", train_sub, k_main
    for f in range(cfg["cv_folds"]):
        yield f"{ds}_cv{f}_chain", np.setdiff1d(train_sub, load_split(cfg, ds, f"cv{f}_val")), k_main
    for k in cfg["sensitivity"]["pca_k"]:
        yield f"{ds}_k{k}_chain", train_sub, int(k)
    for fam in cfg["zeroday"].get(ds, []) + cfg["zeroday"].get("rare", {}).get(ds, []):
        keep = train_sub[family[train_sub] != fam]
        if len(keep) == len(train_sub):
            raise ValueError(f"zero-day family {fam!r} not found in {ds} train_sub")
        yield f"{ds}_zd_{fam}_chain", keep, k_main


def main():
    """Fit all chains, save them, and write the k summary and variance curves."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[],
                    help="fit only this chain (repeatable); other chains and their pca_k.json entries are kept")
    only = ap.parse_args().only
    cfg = load_defaults()
    out_dir = PROJECT_ROOT / cfg["paths"]["processed"]
    results = PROJECT_ROOT / cfg["paths"]["results"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pca_k, curves = {}, []
    if only:  # keep the other chains' records
        pca_k = json.loads((results / "pca_k.json").read_text())
        old = pd.read_csv(results / "pca_variance_curve.csv")
        curves = old[~old["chain"].isin(only)].to_dict("records")
    for ds in DATASETS:
        df = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interim"] / f"{FRAMES[ds]}.parquet")
        family = df["family"].to_numpy()
        for name, idx, n_comp in chain_jobs(cfg, ds, family):
            if only and name not in only:
                continue
            chain = Chain(n_components=n_comp).fit(df, idx)
            chain.save(out_dir / f"{name}.pkl")
            pca_k[name] = {"k": chain.k_, "n_fit": int(len(idx)),
                           "variance_at_k": round(float(chain.variance_curve_[chain.k_ - 1]), 6)}
            curves += [{"chain": name, "component": i + 1, "cumulative_variance": v}
                       for i, v in enumerate(chain.variance_curve_)]
            print(f"{name:45s} k={chain.k_:3d} n_fit={len(idx)}")
    (results / "pca_k.json").write_text(json.dumps(pca_k, indent=2) + "\n")
    pd.DataFrame(curves).to_csv(results / "pca_variance_curve.csv", index=False)


if __name__ == "__main__":
    main()
