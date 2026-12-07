"""Run one experiment (I11 step 8.3, S4 §2).

  .venv/bin/python scripts/run_experiment.py --exp NAME --dataset unsw|cicids|cicids_day|unsw42 \
      --seed S [--set key=value ...] [--smoke]

1. defaults + overrides; seed_all, run folder, config.yaml, environment.txt, stdout.log;
2. load the splits, copy the indices used and the chain into the run folder,
   assert chain.fit_index_ ⊆ train_sub;
3. transform, partition, prepare the clients, run federated (``--set fl=off`` → centralized);
4. evaluate the test set once with the best weights (CICIDS: also the ``outside`` rows,
   inference only → metrics_outside.json);
5. predictions.npz (y_true, y_prob, y_pred, family, test_idx) and metrics.json.
``--smoke`` takes lr / batch / E / ratio / clip_mult / max_rounds from the ``smoke:`` block;
otherwise they come from results/tuning/final_{ds}.json (step 9.5); cicids_day / unsw42 have no
federated grid of their own and reuse their parent dataset's final config (I1 F8).
Classical models (``run.model=lr|rf|xgb|mlp``, needs ``fl=off``) are fitted once with the
hyperparameters in results/tuning/{model}_{ds}_best.json, without resampling (as tuned);
``run.train_set=pool`` fits them on the training pool minus the validation rows (D7, I1 F9).
Sensitivity knobs (Phase 10 block 7, one at a time on top of the final config):
``run.qubits`` / ``run.layers`` (QNN width / layers per block), ``run.pca_k`` (the fixed-k chain
{ds}_k{k}_chain.pkl from step 3.2), ``run.lr_mult`` (lr × mult; the base lr is kept as ``lr_base``).
Zero-day (block 8): ``run.zeroday_family=F`` removes F from train_sub and val, uses the chain
fitted without F ({ds}_zd_{F}_chain.pkl), keeps the full test set and adds ``zeroday`` to
metrics.json (held-out recall, benign FPR). The split files saved are the indices actually used.
MIA shadows (block 11): ``run.mia_shadow=i`` trains on shadow chunk i of ``unused``
(fqids.privacy.mia.mia_rows, seed ``mia.shadow_seed``) in place of train_sub, with a chain
fitted on that chunk (I1 F12); everything else as the target config.
ρ ablation (block 12): ``run.train_device=default.mixed`` and ``run.train_noise_p=p`` train (and
score) the QNN on the density-matrix simulator with depolarizing noise p after every gate (E18).
"""
import argparse
import copy
import json
import pickle
import shutil
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fqids.config import (PROJECT_ROOT, load_defaults, make_run_dir, save_config, seed_all,
                          tee_stdout, write_environment)
from fqids.paper_protocol import assert_protocol_ready
from fqids.fl.client import Client
from fqids.fl.server import run_federated
from fqids.metrics import detection_metrics
from fqids.models.baselines.classical import MODELS as CLASSICAL, make_classical, prob_attack
from fqids.models.baselines.vqc import VQC
from fqids.models.mlp import BoundedOutputMLP, MatchedMLP, SinusoidalMLP
from fqids.models.qnn import QNN
from fqids.privacy.mia import mia_rows
from fqids.partition import partition, write_counts
from fqids.preprocess import Chain
from fqids.train import evaluate_loss, train_centralized
from fqids.zeroday import all_family_recall, drop_family, zeroday_metrics

FRAMES = {"unsw": ("unsw34_train", "unsw34_test"), "unsw42": ("unsw42_train", "unsw42_test"),
          "cicids": ("cicids_clean", "cicids_clean"), "cicids_day": ("cicids_clean", "cicids_clean")}
TUNED_KEYS = ("lr", "batch", "local_epochs", "ratio", "clip_mult")
# parameter-matched MLP and the two controls of manuscript Section 4.3 / Table 10; the controls use the matched
# MLP's tuned training values (final_mlp_matched_{ds}.json)
MLP_FAMILY = {"mlp_matched": MatchedMLP, "mlp_sin": SinusoidalMLP, "mlp_bounded": BoundedOutputMLP}
PARENT = {"cicids_day": "cicids", "unsw42": "unsw"}  # final-config source for the check datasets (I1 F8)
CHUNK = 50_000  # rows per prediction batch (memory only; does not affect results)


def apply_overrides(cfg, pairs):
    """Apply ``key.sub=value`` overrides (values parsed as YAML); returns (cfg, federated?)."""
    federated = True
    for pair in pairs:
        key, value = pair.split("=", 1)
        if key == "fl" and value == "off":
            federated = False
            continue
        node, parts = cfg, key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg, federated


def resolve_run(cfg, ds, smoke):
    """Fill cfg["run"]: model/strategy/partition/ε/QKD from ``main:``; training values from smoke or 9.5."""
    main, given = cfg["main"], cfg.get("run", {})
    if given.get("model") in CLASSICAL:
        tuned = {"strategy": "none"}  # classical baselines are tuned and fitted without resampling
    elif smoke:
        tuned = {k: cfg["smoke"][k] for k in ("max_rounds", "lr", "batch", "local_epochs", "ratio", "clip_mult")}
    else:
        tag = {"vqc": "vqc_", **{m: "mlp_matched_" for m in MLP_FAMILY}}.get(given.get("model"), "")
        path = PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"final_{tag}{PARENT.get(ds, ds)}.json"
        if path.exists():
            tuned = json.loads(path.read_text())
        elif all(k in given for k in TUNED_KEYS):
            tuned = {}  # tuning runs (9.4) pass every training value as --set run.<key>=…
        else:
            raise SystemExit(f"{path} missing: run tuning (steps 9.3–9.5), pass run.{{{','.join(TUNED_KEYS)}}}, or use --smoke")
    run = {"max_rounds": cfg["fl"]["max_rounds"], "patience": cfg["fl"]["patience"], "dropout": 0.0, "eval_test": True,
           "train_set": "train_sub",
           "partition": main["partition"], "strategy": main["strategy"], "epsilon": main["epsilon"],
           "qkd": main["qkd"], "model": main["model"], **tuned}
    cfg["run"] = {**run, **cfg.get("run", {})}
    mult = cfg["run"].get("lr_mult")
    if mult is not None and "lr_base" not in cfg["run"]:
        cfg["run"]["lr_base"] = cfg["run"]["lr"]
        cfg["run"]["lr"] = cfg["run"]["lr"] * mult
    return cfg


def load_data(cfg, ds):
    """Return (train_frame, test_frame, splits dict) for dataset ``ds`` (plus ``pool`` if training on it)."""
    interim, folder = PROJECT_ROOT / cfg["paths"]["interim"], PROJECT_ROOT / cfg["paths"]["splits"]
    tr_name, te_name = FRAMES[ds]
    train = pd.read_parquet(interim / f"{tr_name}.parquet")
    test = train if te_name == tr_name else pd.read_parquet(interim / f"{te_name}.parquet")
    names = ["train_sub", "val", "test"] + (["outside"] if ds == "cicids" else [])
    names += ["pool"] if cfg["run"]["train_set"] == "pool" else []
    names += ["unused"] if cfg["run"].get("mia_shadow") is not None else []
    return train, test, {n: np.load(folder / f"{ds}_{n}.npy") for n in names}


def copy_inputs(cfg, ds, run_dir, splits, frame=None):
    """Save the split indices used and the chain into the run folder; return the chain.

    MIA shadow runs fit a fresh chain on their chunk (``frame`` = the training frame)."""
    folder = PROJECT_ROOT / cfg["paths"]["splits"]
    (run_dir / "splits").mkdir()
    for name, idx in splits.items():  # the indices actually used (zero-day runs drop a family)
        np.save(run_dir / "splits" / f"{ds}_{name}.npy", idx)
    k, zd = cfg["run"].get("pca_k"), cfg["run"].get("zeroday_family")
    if sum(v is not None for v in (k, zd, cfg["run"].get("mia_shadow"))) > 1:
        raise SystemExit("run.pca_k, run.zeroday_family and run.mia_shadow cannot be combined")
    if cfg["run"].get("mia_shadow") is not None:
        chain = Chain().fit(frame, splits["train_sub"])
        chain.save(run_dir / "chain.pkl")
        return chain
    name = f"{ds}_k{k}_chain.pkl" if k is not None else f"{ds}_zd_{zd}_chain.pkl" if zd is not None else f"{ds}_chain.pkl"
    src = PROJECT_ROOT / cfg["paths"]["processed"] / name
    shutil.copy(src, run_dir / "chain.pkl")
    chain = Chain.load(src)
    assert set(chain.fit_index_.tolist()) <= set(splits["train_sub"].tolist()), "chain fitted outside train_sub"
    return chain


def make_model(cfg, k, rng):
    """The QNN, or the MLP matched to its parameter count (classical models: ``train_classical``)."""
    name = cfg["run"]["model"]
    if name == "qnn":
        return QNN(k, qubits=cfg["run"].get("qubits"), layers_per_block=cfg["run"].get("layers"), rng=rng,
                   device=cfg["run"].get("train_device", "default.qubit"), noise_p=cfg["run"].get("train_noise_p", 0.0))
    if name == "vqc":  # VQC-style baseline, our configuration (I15)
        return VQC(k, rng)
    if name in MLP_FAMILY:  # the throwaway QNN only gives the target count; its rng is not the run's
        return MLP_FAMILY[name](k, QNN(k, rng=np.random.default_rng(0)).n_params(), rng)
    raise SystemExit(f"model {name!r} not implemented")


def train_rows(splits, train_set):
    """Training row indices: train_sub, or the pool minus the validation rows (never fit on val)."""
    if train_set == "train_sub":
        return splits["train_sub"]
    if train_set == "pool":
        return np.setdiff1d(splits["pool"], splits["val"])
    raise SystemExit(f"unknown run.train_set {train_set!r}")


def train_classical(cfg, ds, X, y, seed, run_dir):
    """Fit the classical model with its tuned hyperparameters; save it as model.pkl."""
    name = cfg["run"]["model"]
    path = PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"{name}_{ds}_best.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run scripts/tune.py --model {name} --dataset {ds}")
    params = json.loads(path.read_text())["params"]
    model = make_classical(name, params, seed).fit(X, y)
    (run_dir / "model.pkl").write_bytes(pickle.dumps(model))
    return model, {"params": params, "params_source": path.name}


def build_clients(cfg, X, y, model, rng, run_dir):
    """Partition train_sub, write client counts, and prepare each client's data."""
    run = cfg["run"]
    parts = partition(y, run["partition"], cfg["fl"]["clients"], rng)
    write_counts(parts, y, run_dir / "client_counts.csv")
    clients = [Client(i, X[p], y[p], copy.deepcopy(model)) for i, p in enumerate(parts)]
    logs = [c.prepare(run["strategy"], run["ratio"], rng) for c in clients]
    (run_dir / "prepare_log.json").write_text(json.dumps(logs, indent=1, default=float) + "\n")
    return clients


def train_central(cfg, X, y, Xv, yv, model, rng, run_dir):
    """Centralized ablation: one 'client' prepared on all of train_sub, plain training, no DP/QKD."""
    run = cfg["run"]
    c = Client(0, X, y, model)
    c.prepare(run["strategy"], run["ratio"], rng)
    best, hist = train_centralized(model, c.X, c.y, Xv, yv, run["lr"], run["batch"], run["max_rounds"],
                                   run["patience"], sample_weight=c.weight, rng=rng)
    pd.DataFrame(hist).to_csv(run_dir / "per_round.csv", index=False)
    torch.save(model.state_dict(), run_dir / "last.pt")
    torch.save(best, run_dir / "best.pt")
    return best


OUTSIDE_CHUNK = 200_000  # rows per chunk when scoring CICIDS outside rows (memory only; results identical)


def predict(model, X):
    """P(attack) for X in chunks (classical models: predict_proba)."""
    if hasattr(model, "predict_proba"):
        return np.concatenate([prob_attack(model, X[s:s + CHUNK]) for s in range(0, len(X), CHUNK)])
    with torch.no_grad():
        return np.concatenate([model(torch.as_tensor(X[s:s + CHUNK])).numpy() for s in range(0, len(X), CHUNK)])


def full_metrics(y, prob, family, thr):
    """Detection metrics (step 9.1) plus the test BCE."""
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    bce = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {**detection_metrics(y, prob, family, thr), "bce": bce}


def evaluate_and_save(cfg, ds, model, chain, train, test, splits, run_dir, extra):
    """Score the test set once (and CICIDS outside rows), write predictions.npz and metrics.json."""
    thr = cfg["metrics"]["threshold"]
    te = test.iloc[splits["test"]]
    prob, y = predict(model, chain.transform(te)), te["y"].to_numpy()
    np.savez(run_dir / "predictions.npz", y_true=y, y_prob=prob, y_pred=(prob > thr).astype(int),
             family=te["family"].to_numpy().astype(str), test_idx=splits["test"])
    metrics = {**full_metrics(y, prob, te["family"].to_numpy(), thr), **extra}
    if cfg["run"].get("zeroday_family") is not None:
        zd = cfg["run"]["zeroday_family"]
        metrics["zeroday"] = zeroday_metrics(y, prob, te["family"].to_numpy(), zd, thr)
        if ds in ("cicids", "cicids_day"):  # every flow of the family (none was trained on), see fqids.zeroday
            rows = np.flatnonzero(train["family"].to_numpy().astype(str) == zd)
            metrics["zeroday_all"] = all_family_recall(predict(model, chain.transform(train.iloc[rows])), zd, thr)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if "outside" in splits:
        # 2.38 M CICIDS rows: transform and score in chunks; one pass peaked at 7–9 GB per run (probe 2026-11-23)
        idx = splits["outside"]
        p_out = np.concatenate([predict(model, chain.transform(test.iloc[idx[s:s + OUTSIDE_CHUNK]]))
                                for s in range(0, len(idx), OUTSIDE_CHUNK)])
        y_out, fam_out = test["y"].to_numpy()[idx], test["family"].to_numpy()[idx]
        (run_dir / "metrics_outside.json").write_text(
            json.dumps(full_metrics(y_out, p_out, fam_out, thr), indent=2) + "\n")


def main():
    """Parse arguments and run one experiment end to end."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--dataset", required=True, choices=list(FRAMES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg, federated = apply_overrides(load_defaults(), args.overrides)
    cfg = resolve_run(cfg, args.dataset, args.smoke)
    cfg["run"].update(exp=args.exp, dataset=args.dataset, seed=args.seed, federated=federated)
    if not args.smoke:
        assert_protocol_ready(cfg)
    seed_all(args.seed)
    run_dir = make_run_dir(args.exp, args.dataset, args.seed, runs_root=PROJECT_ROOT / cfg["paths"]["runs"])
    save_config(run_dir, cfg)
    write_environment(run_dir)
    tee = tee_stdout(run_dir)
    try:
        run(cfg, args, federated, run_dir)
    finally:
        tee.close()


def run(cfg, args, federated, run_dir):
    """Steps 2–5 of the module docstring."""
    t_start = time.perf_counter()
    init_rng, data_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(2))
    train, test, splits = load_data(cfg, args.dataset)
    zd = cfg["run"].get("zeroday_family")
    if zd is not None:
        fam = train["family"].to_numpy().astype(str)
        # val may hold none of a rare family (Heartbleed: 0 of 11 flows)
        splits = {**splits, "train_sub": drop_family(splits["train_sub"], fam, zd),
                  "val": drop_family(splits["val"], fam, zd, required=False)}
    shadow = cfg["run"].get("mia_shadow")
    if shadow is not None:
        mia = cfg["mia"]
        rows = mia_rows(splits["train_sub"], splits["unused"], mia["n_eval"], mia["shadows"], mia["shadow_seed"])
        splits = {**splits, "train_sub": rows["chunks"][int(shadow)]}
    chain = copy_inputs(cfg, args.dataset, run_dir, splits, frame=train)
    rows = train_rows(splits, cfg["run"]["train_set"])
    X, y = chain.transform(train.iloc[rows]), train["y"].to_numpy()[rows]
    Xv, yv = chain.transform(train.iloc[splits["val"]]), train["y"].to_numpy()[splits["val"]]
    if cfg["run"]["model"] in CLASSICAL:
        return run_classical(cfg, args, federated, run_dir, (train, test, splits, chain), (X, y, Xv, yv), t_start)
    if cfg["run"]["train_set"] != "train_sub":
        raise SystemExit("run.train_set=pool is for classical baselines only")
    model = make_model(cfg, chain.k_, init_rng)
    print(f"run {run_dir.name}: k={chain.k_} params={model.n_params()} federated={federated}", flush=True)
    t_train = time.perf_counter()
    if federated:
        clients = build_clients(cfg, X, y, model, data_rng, run_dir)
        res = run_federated(cfg, clients, Xv, yv, run_dir, args.seed)
        best, extra = res["best_state"], {"rounds": res["rounds"], "best_round": res["best_round"]}
    else:
        best, extra = train_central(cfg, X, y, Xv, yv, model, data_rng, run_dir), {}
    model.load_state_dict(best)
    extra.update(best_val_loss=evaluate_loss(model, Xv, yv), train_wall_time_s=time.perf_counter() - t_train,
                 total_wall_time_s=time.perf_counter() - t_start, k=chain.k_,
                 n_params=model.n_params(), depth=model.depth())
    if not cfg["run"]["eval_test"]:  # tuning run: the test set is never touched (S4 §1)
        (run_dir / "metrics.json").write_text(json.dumps(extra, indent=2) + "\n")
        print(f"done (no test): best_val_loss={extra['best_val_loss']:.4f}", flush=True)
        return
    evaluate_and_save(cfg, args.dataset, model, chain, train, test, splits, run_dir, extra)
    m = json.loads((run_dir / "metrics.json").read_text())
    print(f"done: accuracy={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} roc_auc={m['roc_auc']}", flush=True)



def run_classical(cfg, args, federated, run_dir, data, arrays, t_start):
    """Classical baseline: fit once, record the val log loss, score the test set once."""
    if federated:
        raise SystemExit("classical baselines run centralized: pass --set fl=off")
    train, test, splits, chain = data
    X, y, Xv, yv = arrays
    print(f"run {run_dir.name}: k={chain.k_} model={cfg['run']['model']} train_rows={len(y)}", flush=True)
    t_train = time.perf_counter()
    model, extra = train_classical(cfg, args.dataset, X, y, args.seed, run_dir)
    pv = np.clip(predict(model, Xv), 1e-12, 1 - 1e-12)
    extra.update(best_val_loss=float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))),
                 train_wall_time_s=time.perf_counter() - t_train, total_wall_time_s=time.perf_counter() - t_start,
                 k=chain.k_, n_train=int(len(y)))
    if not cfg["run"]["eval_test"]:
        (run_dir / "metrics.json").write_text(json.dumps(extra, indent=2) + "\n")
        return
    evaluate_and_save(cfg, args.dataset, model, chain, train, test, splits, run_dir, extra)
    m = json.loads((run_dir / "metrics.json").read_text())
    print(f"done: accuracy={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} roc_auc={m['roc_auc']}", flush=True)


if __name__ == "__main__":
    main()
