"""Stratified CICIDS2017 subsample (I11 step 1.4, S4 §4).

Paper Table 2 protocol (always): ``protocol_subsample_attack_target`` 54,180 rows,
``subsample_rows_target`` 138,450, ~39.1% attack. Rebuild after changes::

  python -m fqids.data.subsample
  python -m fqids.splits
"""
import numpy as np
import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults


def family_sizes(counts, frac, min_per_family):
    return {f: min(c, max(min_per_family, round(frac * c)))
            for f, c in counts.items() if f != "BENIGN"}


def benign_size(n_attack, share):
    return round(n_attack * share / (1 - share))


def benign_size_attack_target(n_attack, attack_share):
    return round(n_attack * (1 - attack_share) / attack_share)


def _benign_count(n_attack, cfg, cleaned_benign_share):
    mode = cfg.get("benign_share", "cleaned")
    if mode == "attack_target":
        return benign_size_attack_target(n_attack, cfg["attack_share_target"])
    if mode == "cleaned":
        return benign_size(n_attack, cleaned_benign_share)
    raise ValueError(f"unsupported benign_share {mode!r}")


def _protocol_attack_target(cfg):
    return int(cfg["protocol_subsample_attack_target"])


def subsample_cicids(family, cfg, rng):
    """Return sorted row indices of the stratified subsample (paper protocol)."""
    counts = family.value_counts()
    cleaned_benign_share = counts["BENIGN"] / len(family)
    sizes = family_sizes(counts, cfg["subsample_frac"], cfg["min_per_family"])
    fam_arr = family.to_numpy()

    n_attack_tgt = _protocol_attack_target(cfg)
    n_benign_tgt = int(cfg["subsample_rows_target"]) - n_attack_tgt
    if n_benign_tgt < 0:
        raise ValueError("protocol_subsample_attack_target exceeds subsample_rows_target")
    picked_att = []
    for fam in sorted(sizes):
        rows = np.flatnonzero(fam_arr == fam)
        picked_att.append(rng.choice(rows, size=sizes[fam], replace=False))
    attack_idx = np.concatenate(picked_att) if picked_att else np.array([], dtype=np.int64)
    if len(attack_idx) < n_attack_tgt:
        pool = np.flatnonzero(fam_arr != "BENIGN")
        rest = np.setdiff1d(pool, attack_idx)
        need = n_attack_tgt - len(attack_idx)
        if len(rest) < need:
            raise ValueError(f"not enough attack rows for protocol target ({need} needed, {len(rest)} left)")
        attack_idx = np.concatenate([attack_idx, rng.choice(rest, size=need, replace=False)])
    elif len(attack_idx) > n_attack_tgt:
        attack_idx = rng.choice(attack_idx, size=n_attack_tgt, replace=False)
    ben_rows = np.flatnonzero(fam_arr == "BENIGN")
    if len(ben_rows) < n_benign_tgt:
        raise ValueError(f"not enough BENIGN rows for protocol subsample ({n_benign_tgt} needed)")
    benign_idx = rng.choice(ben_rows, size=n_benign_tgt, replace=False)
    return np.sort(np.concatenate([attack_idx, benign_idx]))


def main():
    d = load_defaults()
    clean = pd.read_parquet(PROJECT_ROOT / d["paths"]["interim"] / "cicids_clean.parquet",
                            columns=["family"])
    idx = subsample_cicids(clean["family"], d["cicids"], np.random.default_rng(d["seeds"]["data_seed"]))
    out = PROJECT_ROOT / d["paths"]["splits"] / "cicids_subsample_idx.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, idx)
    sub = clean["family"].iloc[idx]
    n_att = int((sub != "BENIGN").sum())
    print(len(idx), n_att, f"attack_share={100 * n_att / len(idx):.2f}%",
          sub.value_counts().to_dict())


if __name__ == "__main__":
    main()