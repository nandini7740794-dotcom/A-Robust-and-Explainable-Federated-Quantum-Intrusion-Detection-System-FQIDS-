"""Checks on the chains written by scripts/fit_chains.py (I11 step 3.2)."""
import json

import numpy as np
import pandas as pd
import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.preprocess import Chain
from fqids.splits import DATASETS

CFG = load_defaults()
PROCESSED = PROJECT_ROOT / CFG["paths"]["processed"]
SPLITS = PROJECT_ROOT / CFG["paths"]["splits"]


def split(ds, name):
    """Load one saved split."""
    return np.load(SPLITS / f"{ds}_{name}.npy")


@pytest.mark.parametrize("ds", DATASETS)
def test_main_and_sensitivity_chains(ds):
    """Main and k-sensitivity chains exist, are fitted on exactly train_sub, and have the right k."""
    train_sub = split(ds, "train_sub")
    main = Chain.load(PROCESSED / f"{ds}_chain.pkl")
    assert np.array_equal(main.fit_index_, train_sub)
    for k in CFG["sensitivity"]["pca_k"]:
        chain = Chain.load(PROCESSED / f"{ds}_k{k}_chain.pkl")
        assert chain.k_ == k and np.array_equal(chain.fit_index_, train_sub)


@pytest.mark.parametrize("ds", DATASETS)
def test_cv_chains(ds):
    """Each fold chain is fitted on train_sub minus that fold's held-out rows (and never on them)."""
    train_sub = split(ds, "train_sub")
    for f in range(CFG["cv_folds"]):
        held = split(ds, f"cv{f}_val")
        idx = Chain.load(PROCESSED / f"{ds}_cv{f}_chain.pkl").fit_index_
        assert np.array_equal(np.sort(idx), np.setdiff1d(train_sub, held))
        assert not np.intersect1d(idx, held).size


@pytest.mark.parametrize("ds,frame", [("unsw", "unsw34_train"), ("cicids", "cicids_clean")])
def test_zero_day_chains(ds, frame):
    """Zero-day chains are fitted on train_sub without the held-out family."""
    family = pd.read_parquet(PROJECT_ROOT / CFG["paths"]["interim"] / f"{frame}.parquet",
                             columns=["family"])["family"].to_numpy()
    train_sub = split(ds, "train_sub")
    for fam in CFG["zeroday"][ds]:
        idx = Chain.load(PROCESSED / f"{ds}_zd_{fam}_chain.pkl").fit_index_
        assert set(idx) <= set(train_sub)
        assert not (family[idx] == fam).any()
        assert len(idx) == (family[train_sub] != fam).sum()


def test_pca_k_summary():
    """results/pca_k.json lists every chain with its k."""
    pca_k = json.loads((PROJECT_ROOT / CFG["paths"]["results"] / "pca_k.json").read_text())
    n_zd = sum(len(CFG["zeroday"][d]) + len(CFG["zeroday"].get("rare", {}).get(d, [])) for d in ("unsw", "cicids"))
    per_ds = 1 + CFG["cv_folds"] + len(CFG["sensitivity"]["pca_k"])
    assert len(pca_k) == per_ds * len(DATASETS) + n_zd
