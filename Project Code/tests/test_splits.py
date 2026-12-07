"""Tests for the splits (I11 step 2.1)."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.splits import (DATASETS, POOL_SETS, _attack_mask, _split_attack_fraction, build_splits,
                          npy_sha256)

CFG = load_defaults()
SPLITS = PROJECT_ROOT / CFG["paths"]["splits"]
EXPECTED = {  # Table 2: 20,000-record subset = 18,000 fit + 2,000 validation
    "unsw": {"pool": 95251, "val": 2000, "train_sub": 18000, "unused": 75251, "test": 82332},
    "unsw42": {"pool": 106800, "val": 2000, "train_sub": 18000, "unused": 86800, "test": 82332},
    "cicids": {"pool": 110760, "val": 2000, "train_sub": 18000, "unused": 90760,
               "test": 27690, "outside": 2382348},
}


@pytest.fixture(scope="module")
def splits():
    """All splits rebuilt in memory."""
    return {ds: build_splits(ds) for ds in DATASETS}


@pytest.mark.parametrize("ds", sorted(EXPECTED))
def test_sizes(ds, splits):
    """Exact sizes from the plan."""
    for name, n in EXPECTED[ds].items():
        assert len(splits[ds][name]) == n, (ds, name)


def test_cicids_protocol_test_attack_count(splits):
    """CICIDS test split: 10,836 attacks / 16,854 benign (Table 2)."""
    family = pd.read_parquet(PROJECT_ROOT / CFG["paths"]["interim"] / "cicids_clean.parquet",
                             columns=["family"])["family"].to_numpy()
    test = splits["cicids"]["test"]
    n_att = int(_attack_mask(family, test).sum())
    assert n_att == CFG["cicids"]["protocol_test_attack_target"]
    assert len(test) == CFG["cicids"]["protocol_test_size"]


def test_unsw_protocol_fit_attack_fraction(splits):
    """UNSW 18,000-record fit subset ~68% attack."""
    family = pd.read_parquet(PROJECT_ROOT / CFG["paths"]["interim"] / "unsw34_train.parquet",
                             columns=["family"])["family"].to_numpy()
    fit = splits["unsw"]["train_sub"]
    frac = _attack_mask(family, fit).mean()
    assert frac == pytest.approx(CFG["train_subsample_attack_frac"], abs=0.005)


def test_split_attack_fraction_synthetic():
    """Attack-fraction subsample hits target on synthetic labels."""
    family = np.array(["Normal"] * 50 + ["DoS"] * 50)
    idx = np.arange(100)
    _, pick = _split_attack_fraction(idx, family, 40, 0.68, seed=0)
    assert len(pick) == 40
    assert _attack_mask(family, pick).mean() == pytest.approx(0.68, abs=0.05)


def test_day_split_sizes(splits):
    """Day split: train pool + test = subsample; 20,000-record subset = 18,000 fit + 2,000 validation."""
    s = splits["cicids_day"]
    assert len(s["pool"]) + len(s["test"]) == CFG["cicids"]["subsample_rows_target"]
    assert len(s["val"]) == 2000 and len(s["train_sub"]) == 18000


@pytest.mark.parametrize("ds", DATASETS)
def test_pairwise_disjoint_and_cover(ds, splits):
    """val, train_sub, unused (and test/outside for CICIDS) are pairwise disjoint; pool is covered."""
    s = splits[ds]
    names = list(POOL_SETS) + [n for n in ("test", "outside") if ds.startswith("cicids") and n in s]
    for a, b in itertools.combinations(names, 2):
        assert not np.intersect1d(s[a], s[b]).size, (ds, a, b)
    assert np.array_equal(np.sort(np.concatenate([s[n] for n in POOL_SETS])), s["pool"])


@pytest.mark.parametrize("ds", DATASETS)
def test_cv_folds_partition_train_sub(ds, splits):
    """The 5 CV held-out folds are disjoint and together equal train_sub."""
    s = splits[ds]
    folds = [s[f"cv{k}_val"] for k in range(CFG["cv_folds"])]
    assert np.array_equal(np.sort(np.concatenate(folds)), s["train_sub"])


def test_rebuild_matches_manifest(splits):
    """Rebuilding gives the same SHA-256 as splits/manifest.json and the saved files."""
    manifest = json.loads((SPLITS / "manifest.json").read_text())
    for ds, sets in splits.items():
        for name, arr in sets.items():
            fname = f"{ds}_{name}.npy"
            assert npy_sha256(arr) == manifest[fname]["sha256"], fname
            assert np.array_equal(np.load(SPLITS / fname), arr), fname