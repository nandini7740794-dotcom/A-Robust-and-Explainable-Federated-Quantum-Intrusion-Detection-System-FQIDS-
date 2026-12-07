"""Train / validation / test / CV splits (I11 step 2.1, S4 §5).

Everything is stratified by ``family``; randomness comes from ``seeds.data_seed``
(sklearn ``random_state``). sklearn rounds the held-out part up.

UNSW pool draw uses ``train_subsample_attack_frac`` (68% attack on the 20k subset / 18k fit);
CICIDS test uses ``protocol_test_attack_target`` (10,836 attacks).
Rebuild after changing settings::

  python -m fqids.data.subsample
  python -m fqids.splits

Index spaces:
  unsw, unsw42   - pool sets index ``data/interim/unsw{34,42}_train.parquet``;
                   ``test`` indexes ``data/interim/unsw{34,42}_test.parquet`` (the official file).
  cicids, cicids_day - all sets index ``data/interim/cicids_clean.parquet``.

Saved as ``splits/{ds}_{name}.npy`` (sorted int64) plus ``splits/manifest.json`` (SHA-256 per file).
CV folds are saved as the held-out part of each fold: ``{ds}_cv{k}_val.npy``.
"""
import hashlib
import io
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from fqids.config import PROJECT_ROOT, load_defaults

DATASETS = ("unsw", "unsw42", "cicids", "cicids_day")
POOL_SETS = ("val", "train_sub", "unused")  # pairwise-disjoint pool sets


def _split(idx, family, held_out, seed):
    """Stratified split of ``idx``; ``held_out`` is a fraction or an int. Returns (rest, held)."""
    rest, held = train_test_split(idx, test_size=held_out, stratify=family[idx], random_state=seed)
    return rest, held


def _attack_mask(family, idx):
    """Binary attack indicator (UNSW: family != Normal; CICIDS: family != BENIGN)."""
    f = family[idx]
    if np.any(f == "BENIGN"):
        return f != "BENIGN"
    return f != "Normal"


def _split_attack_fraction(idx, family, n, attack_frac, seed):
    """Label-balanced subset of size ``n`` with approximately ``attack_frac`` attacks."""
    if n > len(idx):
        raise ValueError(f"requested {n} rows from pool of {len(idx)}")
    y = _attack_mask(family, idx)
    att, ben = idx[y], idx[~y]
    n_att = min(len(att), max(0, round(n * attack_frac)))
    n_ben = n - n_att
    if len(ben) < n_ben:
        n_ben = len(ben)
        n_att = n - n_ben
    if len(att) < n_att:
        n_att = len(att)
        n_ben = n - n_att
    rng = np.random.default_rng(seed)
    pick = np.concatenate([rng.choice(att, size=n_att, replace=False),
                           rng.choice(ben, size=n_ben, replace=False)])
    rest = np.setdiff1d(idx, pick)
    return rest, pick


def _cicids_test_split(sub, family, cicids_cfg, seed):
    """Test hold-out from subsample with exact protocol attack/benign counts."""
    n_att = int(cicids_cfg["protocol_test_attack_target"])
    test_n = int(cicids_cfg["protocol_test_size"])
    n_ben = test_n - n_att
    y = family[sub] != "BENIGN"
    att, ben = sub[y], sub[~y]
    rng = np.random.default_rng(seed)
    if len(att) < n_att or len(ben) < n_ben:
        raise ValueError("insufficient attack/benign rows in subsample for protocol test split")
    test = np.sort(np.concatenate([rng.choice(att, size=n_att, replace=False),
                                   rng.choice(ben, size=n_ben, replace=False)]))
    pool = np.sort(np.setdiff1d(sub, test))
    return pool, test


def pool_splits(pool, family, cfg):
    """Split a pool into val, train_sub, unused and the CV folds over train_sub."""
    seed = cfg["seeds"]["data_seed"]
    attack_frac = cfg.get("train_subsample_attack_frac")
    if len(pool) > cfg["train_subsample"]:
        if attack_frac is not None:
            unused, subset = _split_attack_fraction(pool, family, cfg["train_subsample"], attack_frac, seed)
        else:
            unused, subset = _split(pool, family, cfg["train_subsample"], seed)
    else:
        unused, subset = np.array([], dtype=np.int64), pool
    train_sub, val = _split(subset, family, cfg["val_size"], seed)
    out = {"pool": pool, "val": val, "train_sub": train_sub, "unused": unused}
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    for k, (_, held) in enumerate(skf.split(train_sub, family[train_sub])):
        out[f"cv{k}_val"] = train_sub[held]
    return out


def _unsw(variant, cfg):
    """Splits for UNSW (variant '34' or '42'): official test, pool = deduped train."""
    interim = PROJECT_ROOT / cfg["paths"]["interim"]
    family = pd.read_parquet(interim / f"unsw{variant}_train.parquet", columns=["family"])["family"].to_numpy()
    n_test = len(pd.read_parquet(interim / f"unsw{variant}_test.parquet", columns=["y"]))
    out = pool_splits(np.arange(len(family)), family, cfg)
    out["test"] = np.arange(n_test)
    return out


def _cicids_frame(cfg):
    """Return (family, day, subsample_idx) for the cleaned CICIDS data."""
    interim = PROJECT_ROOT / cfg["paths"]["interim"]
    df = pd.read_parquet(interim / "cicids_clean.parquet", columns=["family", "day"])
    sub = np.load(PROJECT_ROOT / cfg["paths"]["splits"] / "cicids_subsample_idx.npy")
    return df["family"].to_numpy(), df["day"].to_numpy(), sub


def _cicids(cfg):
    """Random split: subsample → test (20%) and pool; ``outside`` = cleaned rows not in the subsample."""
    family, _, sub = _cicids_frame(cfg)
    pool, test = _cicids_test_split(sub, family, cfg["cicids"], cfg["seeds"]["data_seed"])
    out = pool_splits(pool, family, cfg)
    out["test"] = test
    out["outside"] = np.setdiff1d(np.arange(len(family)), sub)
    return out


def _cicids_day(cfg):
    """Day split (E17): train pool = train_days rows of the subsample, test = test_days rows."""
    family, day, sub = _cicids_frame(cfg)
    days = cfg["cicids"]["day_split"]
    pool = sub[np.isin(day[sub], days["train_days"])]
    out = pool_splits(pool, family, cfg)
    out["test"] = sub[np.isin(day[sub], days["test_days"])]
    return out


def build_splits(ds):
    """Return ``{name: sorted int64 indices}`` for dataset ``ds`` in DATASETS."""
    cfg = load_defaults()
    builders = {"unsw": lambda: _unsw("34", cfg), "unsw42": lambda: _unsw("42", cfg),
                "cicids": lambda: _cicids(cfg), "cicids_day": lambda: _cicids_day(cfg)}
    if ds not in builders:
        raise ValueError(f"unknown dataset {ds!r}")
    return {k: np.sort(np.asarray(v, dtype=np.int64)) for k, v in builders[ds]().items()}


def npy_sha256(arr):
    """SHA-256 of the bytes ``np.save`` writes for ``arr``."""
    buf = io.BytesIO()
    np.save(buf, arr)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def main():
    """Build and save every split; write splits/manifest.json with the SHA-256 of each file."""
    cfg = load_defaults()
    folder = PROJECT_ROOT / cfg["paths"]["splits"]
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for ds in DATASETS:
        for name, arr in build_splits(ds).items():
            fname = f"{ds}_{name}.npy"
            np.save(folder / fname, arr)
            manifest[fname] = {"sha256": npy_sha256(arr), "n": int(len(arr))}
            print(f"{fname:28s} {len(arr):>9,d}")
    sub = np.load(folder / "cicids_subsample_idx.npy")
    manifest["cicids_subsample_idx.npy"] = {"sha256": npy_sha256(sub), "n": int(len(sub))}
    manifest_path.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")


if __name__ == "__main__":
    main()