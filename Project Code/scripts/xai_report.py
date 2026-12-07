"""XAI metrics from results/xai/raw (I11 Phase 15, S4 §16) → results/xai.csv, results/xai_features.csv.

  .venv/bin/python scripts/xai_report.py

Uses whatever SHAP chunks exist (a source is used only when all its chunks are present).
- SHAP-MSE (S4 definition) and seconds per explanation, per source.
- Sparsity: features carrying ``xai.mass`` of |φ|, in PCA space and on the original (mapped-back, one-hot grouped) features.
- Fidelity on seed 0: deletion / insertion AUC, comprehensiveness and sufficiency at ``xai.topk`` (baseline = mean
  background angles).
- Stability (original features): top-k Jaccard across seeds (all pairs), across the CV fold models (all pairs) and
  under 1% noise (vs seed 0). Robustness: Spearman of |φ| clean vs PGD inputs.
- Pipeline check: Spearman between the pipeline-level KernelSHAP (encoded features, grouped) and the mapped-back
  seed-0 attributions on the same rows.
- XGBoost TreeSHAP comparison (clf-xgb seed 0, same rows, PCA space): Spearman and Kendall of global mean |φ| ranks,
  and its local-accuracy gap.
"""
import glob
import itertools
import pickle
import sys

import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, spearmanr

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.xai.metrics import (comp_suff, deletion_insertion, group_onehot, map_back, rank_corr, shap_mse, sparsity,
                               topk_jaccard)

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from shap_eval import CHUNK, PIPE_CHUNK, load_source, task_inputs  # noqa: E402


def load_source_raw(raw, ds, source, n_rows):
    """Concatenated chunks for one source, or None if incomplete."""
    size = PIPE_CHUNK if source == "pipeline" else CHUNK
    files = [raw / f"{ds}_{source}_{c}.npz" for c in range(-(-n_rows // size))]
    if not all(f.exists() for f in files):
        return None
    parts = [np.load(f) for f in files]
    return {"phi": np.concatenate([p["phi"] for p in parts]), "fx": np.concatenate([p["fx"] for p in parts]),
            "X": np.concatenate([p["X"] for p in parts]), "base": float(parts[0]["base"]),
            "secs": float(np.mean([p["secs"] for p in parts]))}


def original(phi, chain):
    """PCA-space φ → grouped original-feature φ and names."""
    return group_onehot(map_back(phi, chain.pca_.components_), chain.feature_names_, chain.onehot_groups_)


def report_dataset(cfg, ds):
    """Metric rows and the global feature table for one dataset."""
    x = cfg["xai"]
    raw = PROJECT_ROOT / cfg["paths"]["results"] / "xai" / "raw"
    seeds = [f"seed{s}" for s in cfg["seeds"]["main"]]
    folds = [f"fold{i}" for i in range(5)]
    data = {s: load_source_raw(raw, ds, s, x["n_explain"]) for s in seeds + folds + ["noise", "adv"]}
    data["pipeline"] = load_source_raw(raw, ds, "pipeline", x["pipeline_check_rows"])
    data = {k: v for k, v in data.items() if v is not None}
    rows, feats = [], None
    add = lambda m, v, src="", k="": rows.append({"dataset": ds, "metric": m, "source": src, "k": k, "value": v})  # noqa: E731
    chains = {s: load_source(cfg, ds, s)[1] for s in data if s != "pipeline"}
    orig = {s: original(d["phi"], chains[s]) for s, d in data.items() if s != "pipeline"}
    for s, d in data.items():
        if s == "pipeline":
            continue
        add("shap_mse", shap_mse(d["fx"], d["base"], d["phi"]), s)
        add("seconds_per_explanation", d["secs"], s)
        add("sparsity_pca", sparsity(d["phi"], x["mass"]), s)
        add("sparsity_original", sparsity(orig[s][0], x["mass"]), s)
    if "seed0" in data:
        f, X, bg = task_inputs(cfg, ds, "seed0")
        d = data["seed0"]
        base_vec = bg.mean(axis=0)
        dele, ins = deletion_insertion(f, d["X"], d["phi"], base_vec)
        add("deletion_auc", dele, "seed0")
        add("insertion_auc", ins, "seed0")
        for k in x["topk"]:
            if k <= d["phi"].shape[1]:
                comp, suff = comp_suff(f, d["X"], d["phi"], base_vec, k)
                add("comprehensiveness", comp, "seed0", k)
                add("sufficiency", suff, "seed0", k)
        # XGBoost TreeSHAP on the same rows (clf-xgb uses the same chain as the main runs)
        runs = sorted(glob.glob(str(PROJECT_ROOT / cfg["paths"]["runs"] / f"clf-xgb_{ds}_0_*/model.pkl")))
        if runs:
            xgb = pickle.loads(open(runs[-1], "rb").read())
            ex = shap.TreeExplainer(xgb)
            tphi = np.asarray(ex.shap_values(d["X"]))
            margin = xgb.predict(d["X"], output_margin=True)
            add("treeshap_local_accuracy_gap", shap_mse(margin, float(ex.expected_value), tphi), "clf-xgb seed0")
            q_imp, t_imp = np.abs(d["phi"]).mean(axis=0), np.abs(tphi).mean(axis=0)
            add("treeshap_rank_spearman", float(spearmanr(q_imp, t_imp).statistic), "seed0 vs clf-xgb")
            add("treeshap_rank_kendall", float(kendalltau(q_imp, t_imp).statistic), "seed0 vs clf-xgb")
    for k in x["topk"]:
        for name, group in (("seeds", [s for s in seeds if s in orig]), ("folds", [s for s in folds if s in orig])):
            pairs = list(itertools.combinations(group, 2))
            if pairs:
                add(f"stability_jaccard_{name}", float(np.mean([topk_jaccard(orig[a][0], orig[b][0], k) for a, b in pairs])),
                    f"{len(group)} models", k)
        if "noise" in orig and "seed0" in orig:
            add("stability_jaccard_noise", topk_jaccard(orig["seed0"][0], orig["noise"][0], k), "seed0 vs noise", k)
    if "adv" in orig and "seed0" in orig:
        add("robustness_spearman_clean_vs_pgd", rank_corr(orig["seed0"][0], orig["adv"][0]), "seed0 vs adv")
    if "pipeline" in data and "seed0" in orig:
        ch = chains["seed0"]
        pg, _ = group_onehot(data["pipeline"]["phi"], ch.feature_names_, ch.onehot_groups_)
        n = len(pg)
        add("pipeline_check_spearman", rank_corr(orig["seed0"][0][:n], pg), "seed0 mapped-back vs pipeline KernelSHAP")
        add("shap_mse", shap_mse(data["pipeline"]["fx"], data["pipeline"]["base"], data["pipeline"]["phi"]), "pipeline")
    have = [s for s in seeds if s in orig]
    if have:
        names = orig[have[0]][1]
        imp = np.stack([np.abs(orig[s][0]).mean(axis=0) for s in have])
        feats = pd.DataFrame({"dataset": ds, "feature": names, "mean_abs_phi": imp.mean(axis=0),
                              "std_over_seeds": imp.std(axis=0, ddof=1) if len(have) > 1 else np.nan,
                              "n_seeds": len(have)}).sort_values("mean_abs_phi", ascending=False)
        feats["rank"] = np.arange(1, len(feats) + 1)
    return rows, feats


def main():
    """Write results/xai.csv and results/xai_features.csv."""
    cfg = load_defaults()
    rows, feats = [], []
    for ds in ("unsw", "cicids"):
        r, f = report_dataset(cfg, ds)
        rows += r
        if f is not None:
            feats.append(f)
    res = PROJECT_ROOT / cfg["paths"]["results"]
    pd.DataFrame(rows).to_csv(res / "xai.csv", index=False)
    if feats:
        pd.concat(feats).to_csv(res / "xai_features.csv", index=False)
    print(f"{len(rows)} metric rows → {res / 'xai.csv'}")


if __name__ == "__main__":
    main()
