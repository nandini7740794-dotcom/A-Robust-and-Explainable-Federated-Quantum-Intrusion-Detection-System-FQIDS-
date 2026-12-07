"""Tests for the stratified CICIDS subsample (I11 step 1.4)."""
import numpy as np
import pandas as pd
import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.data.subsample import benign_size_attack_target, family_sizes, subsample_cicids

CFG = load_defaults()


@pytest.fixture(scope="module")
def family():
    path = PROJECT_ROOT / CFG["paths"]["interim"] / "cicids_clean.parquet"
    return pd.read_parquet(path, columns=["family"])["family"]


@pytest.fixture(scope="module")
def idx(family):
    return subsample_cicids(family, CFG["cicids"], np.random.default_rng(CFG["seeds"]["data_seed"]))


def test_benign_size_attack_target():
    assert benign_size_attack_target(54180, 0.391) == 84270


def test_total_and_rare_families(family, idx):
    counts = family.iloc[idx].value_counts()
    assert len(idx) == CFG["cicids"]["subsample_rows_target"]
    assert counts["Heartbleed"] == 11
    assert counts["Web Attack - Sql Injection"] == 21
    assert counts["Infiltration"] == 36


def test_protocol_subsample_attack_share(family, idx):
    sub = family.iloc[idx]
    n_att = int((sub != "BENIGN").sum())
    assert n_att == CFG["cicids"]["protocol_subsample_attack_target"]
    assert pytest.approx(100 * n_att / len(idx), rel=1e-3) == 39.1


def test_unique_and_deterministic(family, idx):
    assert len(np.unique(idx)) == len(idx)
    again = subsample_cicids(family, CFG["cicids"], np.random.default_rng(CFG["seeds"]["data_seed"]))
    assert np.array_equal(idx, again)


def test_saved_file_matches(idx):
    saved = np.load(PROJECT_ROOT / CFG["paths"]["splits"] / "cicids_subsample_idx.npy")
    assert np.array_equal(saved, idx)


def test_size_rules():
    sizes = family_sizes({"BENIGN": 9, "big": 100000, "mid": 5000, "tiny": 7}, 0.04, 1000)
    assert sizes == {"big": 4000, "mid": 1000, "tiny": 7}