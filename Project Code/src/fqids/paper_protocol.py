"""Checks that training settings and splits match the published paper (Table 2).

All headline F1 / accuracy values in papers must come from ``runs/*/metrics.json``
after federated training — never from ``configs/paper_targets.yaml``.
``paper_targets.yaml`` is only the acceptance checklist for ``--check-headline``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fqids.config import PROJECT_ROOT, load_defaults, load_paper_targets
from fqids.models.mlp import matched_mlp
from fqids.models.qnn import QNN
from fqids.splits import _attack_mask, build_splits, npy_sha256


def _errors(items):
    return [m for m in items if m]


def verify_training_defaults(cfg):
    ms = cfg["paper_targets"]
    qnn = cfg["qnn"]
    msgs = []
    if qnn["layers_per_block"] != 2:
        msgs.append(f"qnn.layers_per_block must be 2 (Rot, L=2); got {qnn['layers_per_block']}")
    if qnn["rotations"] != 3:
        msgs.append(f"qnn.rotations must be 3 (Rot gate); got {qnn['rotations']}")
    if cfg["zeroday"]["seeds"] != cfg["seeds"]["main"]:
        msgs.append("zeroday.seeds must equal seeds.main (10 seeds for held-out families)")
    if len(cfg["seeds"]["main"]) != ms["experimental_design"]["held_out_family_seeds"]:
        msgs.append("seeds.main length must match paper_targets held_out_family_seeds")
    dp = cfg["dp"]["clip_bound"]
    dp_ms = ms["dp_clip_bound_table_2"]
    for key in ("unsw", "cicids"):
        if dp.get(key) != dp_ms[key]:
            msgs.append(f"dp.clip_bound[{key}]={dp.get(key)!r} expected {dp_ms[key]}")
    pca = cfg["preprocess"]["pca_k_fixed"]
    if pca["unsw"] != ms["preprocess_table_2"]["pca_k_unsw_nb15"]:
        msgs.append("preprocess.pca_k_fixed.unsw must be 30 (Table 2 k)")
    if not cfg["qkd"].get("disable_rekey_for_repro"):
        msgs.append("qkd.disable_rekey_for_repro must be true (Section 5.5 FL path)")
    mm = cfg.get("headline_defaults") or {}
    if mm.get("ratio") != 1.0 or mm.get("clip_mult") != 1.0:
        msgs.append("headline_defaults must set ratio=1.0 and clip_mult=1.0")
    return msgs


def verify_qnn_geometry(cfg):
    ms = cfg["paper_targets"]["circuit"]
    out = []
    for k, ds_key, depth_key in ((30, "unsw_nb15", "unsw_nb15"), (16, "cicids2017", "cicids2017")):
        m = QNN(k, rng=np.random.default_rng(0))
        if m.n_params() != ms["trainable_parameters_P"][ds_key]:
            out.append(f"QNN k={k}: P={m.n_params()} expected {ms['trainable_parameters_P'][ds_key]}")
        depth = m.depth()
        if depth != ms["depth"][depth_key]:
            out.append(f"QNN k={k}: depth={depth} expected {ms['depth'][depth_key]}")
    return out


def verify_matched_mlp_table10(cfg):
    m = matched_mlp(16, QNN(16, rng=np.random.default_rng(0)).n_params(), cfg["mlp_match"])
    t10 = cfg["paper_targets"]["matched_mlp_table_10"]
    hidden = "-".join(map(str, (*m["hidden"], 1)))
    errs = []
    if hidden != t10["cicids2017_architecture"]:
        errs.append(f"CICIDS matched MLP is {hidden}, expected {t10['cicids2017_architecture']}")
    if m["n_params"] != t10["cicids2017_parameters"]:
        errs.append(f"CICIDS matched MLP has {m['n_params']} params, expected {t10['cicids2017_parameters']}")
    return errs


def verify_stored_splits(cfg):
    folder = PROJECT_ROOT / cfg["paths"]["splits"]
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        return ["splits/manifest.json missing: run python -m fqids.splits"]
    manifest = json.loads(manifest_path.read_text())
    errs = []
    rebuilt = {f"{ds}_{name}.npy": arr for ds in ("unsw", "unsw42", "cicids", "cicids_day")
               for name, arr in build_splits(ds).items()}
    for fname, arr in rebuilt.items():
        digest = npy_sha256(arr)
        if fname not in manifest:
            errs.append(f"{fname} not in manifest.json — run python -m fqids.splits")
            continue
        if manifest[fname]["sha256"] != digest:
            errs.append(f"{fname} SHA-256 stale — run python -m fqids.splits")
    return errs


def verify_class_balance(cfg):
    interim = PROJECT_ROOT / cfg["paths"]["interim"]
    splits = PROJECT_ROOT / cfg["paths"]["splits"]
    msgs = []
    cic_path = interim / "cicids_clean.parquet"
    if cic_path.is_file() and (splits / "cicids_test.npy").is_file():
        fam = pd.read_parquet(cic_path, columns=["family"])["family"].to_numpy()
        test = np.load(splits / "cicids_test.npy")
        n_att = int(_attack_mask(fam, test).sum())
        tgt = int(cfg["cicids"]["protocol_test_attack_target"])
        if n_att != tgt:
            msgs.append(f"CICIDS test has {n_att} attack flows, expected {tgt}")
    unsw_path = interim / "unsw34_train.parquet"
    if unsw_path.is_file() and (splits / "unsw_train_sub.npy").is_file():
        fam = pd.read_parquet(unsw_path, columns=["family"])["family"].to_numpy()
        fit = np.load(splits / "unsw_train_sub.npy")
        frac = float(_attack_mask(fam, fit).mean())
        tgt = float(cfg["train_subsample_attack_frac"])
        if abs(frac - tgt) > 0.005:
            msgs.append(f"UNSW fit attack share {frac:.1%}, expected ~{tgt:.0%}")
    return msgs


def verify_protocol(cfg=None):
    cfg = cfg or load_defaults()
    return _errors(verify_training_defaults(cfg) + verify_qnn_geometry(cfg)
                   + verify_matched_mlp_table10(cfg) + verify_stored_splits(cfg)
                   + verify_class_balance(cfg))


def assert_protocol_ready(cfg=None, dataset=None):
    errs = verify_protocol(cfg)
    if errs:
        raise SystemExit("Paper protocol check failed:\n" + "\n".join(f"  - {e}" for e in errs))


def collect_trained_runs(runs_dir):
    """Newest metrics.json per (exp, dataset, seed) from measured training."""
    rows = []
    for m in sorted(Path(runs_dir).glob("*/metrics.json")):
        cfg_doc = yaml.safe_load((m.parent / "config.yaml").read_text())
        met = json.loads(m.read_text())
        run = cfg_doc["run"]
        rows.append({"exp": run["exp"], "dataset": run["dataset"], "seed": int(run["seed"]),
                     "path": str(m.parent), "mtime": m.stat().st_mtime, **met})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values("mtime").drop_duplicates(["exp", "dataset", "seed"], keep="last").drop(columns="mtime")


def verify_headline_f1(runs_dir=None, cfg=None, *, min_seeds=10, atol=1.0):
    cfg = cfg or load_defaults()
    targets = load_paper_targets(cfg)["headline"]["fqids_attack_f1"]
    mapping = {"unsw": "unsw_nb15", "cicids": "cicids2017"}
    runs_dir = runs_dir or PROJECT_ROOT / cfg["paths"]["runs"]
    df = collect_trained_runs(runs_dir)
    if df.empty:
        return ["No trained runs under runs/ — complete the job queue first"]
    main = df[df.exp == "main"]
    msgs = []
    for ds, key in mapping.items():
        sub = main[main.dataset == ds]
        if "f1_attack" not in sub.columns:
            msgs.append(f"main/{ds}: metrics.json missing f1_attack")
            continue
        v = sub["f1_attack"].astype(float)
        if len(v) < min_seeds:
            msgs.append(f"main/{ds}: only {len(v)} seeds (need {min_seeds})")
            continue
        mean_pct = 100.0 * v.mean()
        tgt = float(targets[key])
        if abs(mean_pct - tgt) > atol:
            msgs.append(f"main/{ds}: measured F1 {mean_pct:.1f}% vs paper target {tgt}% (tol {atol} pt)")
    return msgs


def verify_all(cfg=None, runs_dir=None, *, check_headline=False):
    msgs = verify_protocol(cfg)
    if check_headline:
        msgs.extend(verify_headline_f1(runs_dir, cfg))
    return msgs