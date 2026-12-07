"""Hyperparameter tuning by 5-fold CV on train_sub (I11 step 9.3, S4 §12).

  .venv/bin/python scripts/tune.py --model lr|rf|xgb|mlp|qnn|mlp_matched --dataset unsw|cicids|cicids_day|unsw42

Each fold f uses its own chain ({ds}_cv{f}_chain.pkl, fitted on train_sub minus fold f)
and is validated on fold f. Score = mean validation BCE over the folds (lower is better).
  classical: ``tuning.trials`` random draws from configs/search_spaces.yaml (no resampling);
  qnn:       the full grid qnn.lr_grid × qnn.batch_grid × resample.target_ratios with the
             QGAN as resampler, trained once per fold on that fold's minority rows and sampled
             up to each ratio; centralized training with tuning.max_epochs / tuning.patience.
             The 5 fold models of the best configuration are kept (E20).
  vqc:       the same grid and protocol as qnn for the VQC-style baseline (I15, our configuration).
  mlp_matched: the same grid and protocol as qnn with the QNN swapped for the parameter-matched
             MLP ("tuned with the same budget", S4 §8; I11 Phase 10 block 3).
Writes results/tuning/{M}_{D}.csv and results/tuning/{M}_{D}_best.json.
"""
import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from fqids.config import PROJECT_ROOT, load_defaults, load_search_spaces
from fqids.models.baselines.classical import MODELS, make_classical, prob_attack, sample_params
from fqids.models.baselines.vqc import VQC
from fqids.models.mlp import MatchedMLP
from fqids.models.qnn import QNN
from fqids.preprocess import Chain
from fqids.resample.classical import minority_info
from fqids.resample.ctgan_gen import n_to_generate
from fqids.resample.qgan import sample_qgan, train_qgan
from fqids.train import evaluate_loss, train_centralized

FRAMES = {"unsw": "unsw34_train", "unsw42": "unsw42_train", "cicids": "cicids_clean", "cicids_day": "cicids_clean"}


def fold_data(cfg, ds, f):
    """(X_train, y_train, X_held, y_held) for fold f in the fold chain's PCA space."""
    root = PROJECT_ROOT
    df = pd.read_parquet(root / cfg["paths"]["interim"] / f"{FRAMES[ds]}.parquet")
    splits = root / cfg["paths"]["splits"]
    train_sub, held = np.load(splits / f"{ds}_train_sub.npy"), np.load(splits / f"{ds}_cv{f}_val.npy")
    chain = Chain.load(root / cfg["paths"]["processed"] / f"{ds}_cv{f}_chain.pkl")
    tr = np.setdiff1d(train_sub, held)
    assert set(chain.fit_index_.tolist()) == set(tr.tolist()), "fold chain must be fitted on the fold's train part"
    y = df["y"].to_numpy()
    return chain.transform(df.iloc[tr]), y[tr], chain.transform(df.iloc[held]), y[held]


def score(y, p):
    """Validation BCE and ROC-AUC."""
    return float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])), float(roc_auc_score(y, p))


# ---- classical ------------------------------------------------------------------
def tune_classical(name, folds, n_trials, seed):
    """Random search; returns a DataFrame with one row per trial."""
    rng, rows = np.random.default_rng(seed), []
    space = load_search_spaces()[name]
    for t in range(n_trials):
        params = sample_params(space, rng)
        losses, aucs = [], []
        for Xtr, ytr, Xho, yho in folds:
            model = make_classical(name, params, seed).fit(Xtr, ytr)
            loss, auc = score(yho, prob_attack(model, Xho))
            losses.append(loss)
            aucs.append(auc)
        rows.append({"trial": t, "params": json.dumps(params), "fold_val_loss": json.dumps(losses),
                     "mean_val_loss": float(np.mean(losses)), "std_val_loss": float(np.std(losses)),
                     "mean_val_auc": float(np.mean(aucs))})
    return pd.DataFrame(rows)


# ---- QNN ------------------------------------------------------------------------
def qnn_grid(cfg):
    """All (lr, batch, ratio) combinations."""
    return list(itertools.product(cfg["qnn"]["lr_grid"], cfg["qnn"]["batch_grid"], cfg["resample"]["target_ratios"]))


def augment(G, X, y, ratio, rng, min_rows):
    """Add QGAN samples up to ``ratio`` (E13 rules: skip if met or too few minority rows)."""
    minority, n_min, n_maj = minority_info(y)
    if G is None or minority is None or n_min < min_rows or n_min / n_maj >= ratio:
        return X, y
    n = n_to_generate(n_min, n_maj, ratio)
    return np.vstack([X, sample_qgan(G, n, rng)]), np.concatenate([y, np.full(n, minority)])


def build_model(name, k, rng):
    """The QNN or the MLP matched to the QNN's parameter count for k inputs."""
    if name == "qnn":
        return QNN(k, rng=rng)
    if name == "vqc":
        return VQC(k, rng)
    return MatchedMLP(k, QNN(k, rng=np.random.default_rng(0)).n_params(), rng)


def qnn_fold_worker(ds, f, seed, max_epochs, patience, name="qnn"):
    """Fold f: train the QGAN once, then every grid config of model ``name``; returns {config: result}."""
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    cfg = load_defaults()
    Xtr, ytr, Xho, yho = fold_data(cfg, ds, f)
    minority, n_min, _ = minority_info(ytr)
    min_rows = cfg["resample"]["min_rows_generator"]
    G = train_qgan(Xtr[ytr == minority], np.random.default_rng(seed))[0] if minority is not None and n_min >= min_rows else None
    out = {}
    for lr, batch, ratio in qnn_grid(cfg):
        Xa, ya = augment(G, Xtr, ytr, ratio, np.random.default_rng(seed), min_rows)
        model = build_model(name, Xtr.shape[1], np.random.default_rng(seed))
        _, hist = train_centralized(model, Xa, ya, Xho, yho, lr, batch, max_epochs, patience,
                                    rng=np.random.default_rng(seed))
        with torch.no_grad():
            p = model(torch.from_numpy(Xho)).numpy()
        loss, auc = score(yho, p)
        assert abs(loss - evaluate_loss(model, Xho, yho)) < 1e-6
        out[(lr, batch, ratio)] = {"loss": loss, "auc": auc, "epochs": len(hist), "n_aug": len(ya),
                                   "state": model.state_dict()}
    return out


def tune_qnn(ds, seed, max_epochs, patience, n_folds, workers, name="qnn"):
    """Run the folds in parallel; return (table, per-fold results)."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(qnn_fold_worker, [ds] * n_folds, range(n_folds), [seed] * n_folds,
                          [max_epochs] * n_folds, [patience] * n_folds, [name] * n_folds))
    rows = []
    for lr, batch, ratio in qnn_grid(load_defaults()):
        r = [fold[(lr, batch, ratio)] for fold in res]
        losses = [x["loss"] for x in r]
        rows.append({"lr": lr, "batch": batch, "ratio": ratio, "fold_val_loss": json.dumps(losses),
                     "mean_val_loss": float(np.mean(losses)), "std_val_loss": float(np.std(losses)),
                     "mean_val_auc": float(np.mean([x["auc"] for x in r])),
                     "mean_epochs": float(np.mean([x["epochs"] for x in r])),
                     "n_aug": json.dumps([x["n_aug"] for x in r])})
    return pd.DataFrame(rows), res


def main():
    """Tune one model on one dataset and write the CSV, the best config and (QNN) fold models."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS) + ["qnn", "mlp_matched", "vqc"])
    ap.add_argument("--dataset", required=True, choices=list(FRAMES))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    cfg = load_defaults()
    seed, tun, n_folds = cfg["seeds"]["main"][0], cfg["tuning"], cfg["cv_folds"]
    out = PROJECT_ROOT / cfg["paths"]["results"] / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}_{args.dataset}"
    if args.model in ("qnn", "mlp_matched", "vqc"):
        table, res = tune_qnn(args.dataset, seed, tun["max_epochs"], tun["patience"], n_folds, args.workers, args.model)
        best = table.loc[table["mean_val_loss"].idxmin()]
        key = (best["lr"], int(best["batch"]), best["ratio"])
        fold_dir = out / f"{stem}_best_folds"
        fold_dir.mkdir(exist_ok=True)
        for f, fold in enumerate(res):
            torch.save(fold[key]["state"], fold_dir / f"fold{f}.pt")
        best_json = {"batch": int(best["batch"]), "ratio": float(best["ratio"]), "cv_lr": float(best["lr"]),
                     "mean_val_loss": float(best["mean_val_loss"]), "fold_models": str(fold_dir.relative_to(PROJECT_ROOT))}
    else:
        folds = [fold_data(cfg, args.dataset, f) for f in range(n_folds)]
        table = tune_classical(args.model, folds, tun["trials"], seed)
        best = table.loc[table["mean_val_loss"].idxmin()]
        best_json = {"params": json.loads(best["params"]), "mean_val_loss": float(best["mean_val_loss"])}
    table.to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}_best.json").write_text(json.dumps(best_json, indent=2) + "\n")
    print(json.dumps(best_json, indent=2))


if __name__ == "__main__":
    main()
