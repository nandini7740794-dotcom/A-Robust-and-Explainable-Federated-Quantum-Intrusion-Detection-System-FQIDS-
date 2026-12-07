"""QGAN-IDS baseline [6] under our protocol (I11 Phase 11.3, S4 §12, I15 §[6]) → runs/qganids_{ds}_{seed}_*/.

  .venv/bin/python scripts/qganids_baseline.py --dataset unsw --seed 0

Same data, splits and seeds as every other model: the chain is fitted on train_sub only, with PCA to the paper's
6 components (I15: "6 PCA features"), and the [0, π] output divided by π gives the paper's [0, 1] min-max scale. The
generator / discriminator train on the benign train_sub rows; the threshold τ ∈ {0.1, …, 0.9} (the notebook's list) is
chosen on the validation split by macro F1 (the notebook scans thresholds on its test rows; we never touch test for
choices). The test set is scored once. Writes the standard run files (config.yaml, chain.pkl, generator.pt,
discriminator.pt, per_epoch.csv, predictions.npz, metrics.json, environment.txt).
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from fqids.config import PROJECT_ROOT, load_defaults, make_run_dir, save_config, seed_all, write_environment
from fqids.metrics import detection_metrics
from fqids.models.baselines.qgan_ids import attack_score, train_qgan_ids
from fqids.preprocess import Chain

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_experiment import load_data  # noqa: E402

N_FEATURES = 6                                       # I15 §[6]: paper's best configuration
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]   # the notebook's list


def run(ds, seed, epochs=None):
    """Train, choose τ on validation, score test once; return the run folder."""
    cfg = load_defaults()
    cfg["run"] = {"exp": "qganids", "dataset": ds, "seed": seed, "model": "qgan_ids", "pca_k": N_FEATURES,
                  "train_set": "train_sub", "eval_test": True, "epochs": epochs or 80, "source": "I15 [6]"}
    seed_all(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 6]).generate_state(1)[0])
    run_dir = make_run_dir("qganids", ds, seed, runs_root=PROJECT_ROOT / cfg["paths"]["runs"])
    save_config(run_dir, cfg)
    write_environment(run_dir)
    train, test, splits = load_data(cfg, ds)
    chain = Chain(n_components=N_FEATURES).fit(train, splits["train_sub"])
    chain.save(run_dir / "chain.pkl")
    sub, val = splits["train_sub"], splits["val"]
    X = chain.transform(train.iloc[sub]) / np.pi
    y = train["y"].to_numpy()[sub]
    t = time.perf_counter()
    G, D, hist = train_qgan_ids(X[y == 0], rng, epochs=cfg["run"]["epochs"])
    t_train = time.perf_counter() - t
    torch.save(G.state_dict(), run_dir / "generator.pt")
    torch.save(D.state_dict(), run_dir / "discriminator.pt")
    pd.DataFrame(hist).to_csv(run_dir / "per_epoch.csv", index=False)
    sv, yv = attack_score(D, chain.transform(train.iloc[val]) / np.pi), train["y"].to_numpy()[val]
    val_f1 = {tau: detection_metrics(yv, sv, train["family"].to_numpy()[val], 1 - tau)["f1_macro"] for tau in THRESHOLDS}
    tau = max(THRESHOLDS, key=lambda x: (val_f1[x], -x))
    te = test.iloc[splits["test"]]
    s, yt = attack_score(D, chain.transform(te) / np.pi), te["y"].to_numpy()
    thr = 1 - tau
    np.savez(run_dir / "predictions.npz", y_true=yt, y_prob=s, y_pred=(s > thr).astype(int),
             family=te["family"].to_numpy().astype(str), test_idx=splits["test"])
    metrics = {**detection_metrics(yt, s, te["family"].to_numpy(), thr), "tau": tau, "val_f1_macro": val_f1,
               "k": N_FEATURES, "n_params_generator": G.n_params(),
               "n_params_discriminator": sum(p.numel() for p in D.parameters()), "train_wall_time_s": t_train,
               "n_train_benign": int((y == 0).sum())}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    print(f"done {run_dir.name}: tau={tau} accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f} "
          f"({t_train:.0f}s training)", flush=True)
    return run_dir


def main():
    """Parse arguments and run."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["unsw", "cicids"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None, help="smoke tests only; the baseline uses 80")
    args = ap.parse_args()
    run(args.dataset, args.seed, args.epochs)


if __name__ == "__main__":
    main()
