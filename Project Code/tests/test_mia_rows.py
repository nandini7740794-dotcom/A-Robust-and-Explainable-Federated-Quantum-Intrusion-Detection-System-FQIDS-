"""Tests for the MIA row sets (E24)."""
import numpy as np
import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.privacy.mia import mia_rows


def test_disjoint_and_sized():
    """Members ⊂ train_sub; non-members and chunks ⊂ unused, pairwise disjoint; chunk = |train_sub|; deterministic."""
    train_sub, unused = np.arange(0, 100), np.arange(100, 500)
    r = mia_rows(train_sub, unused, 20, 3, seed=0)
    assert len(r["members"]) == 20 and set(r["members"]) <= set(train_sub)
    sets = [set(r["nonmembers"])] + [set(c) for c in r["chunks"]]
    assert all(len(c) == 100 for c in r["chunks"]) and len(r["nonmembers"]) == 20
    assert sum(len(s) for s in sets) == len(set().union(*sets)) and set().union(*sets) <= set(unused)
    r2 = mia_rows(train_sub, unused, 20, 3, seed=0)
    assert all(np.array_equal(a, b) for a, b in zip(r["chunks"], r2["chunks"]))


def test_too_few_rows():
    """Raises when the unused rows cannot hold the non-members plus one shadow chunk."""
    with pytest.raises(ValueError):
        mia_rows(np.arange(100), np.arange(100, 210), 20, 3, seed=0)


def test_more_shadows_than_blocks():
    """Shadows beyond the disjoint blocks get random subsets: same size, never non-members, first blocks unchanged."""
    train_sub, unused = np.arange(0, 100), np.arange(100, 400)        # rest = 280 rows → 2 disjoint blocks
    r3, r8 = mia_rows(train_sub, unused, 20, 3, seed=0), mia_rows(train_sub, unused, 20, 8, seed=0)
    assert len(r8["chunks"]) == 8 and all(len(c) == 100 for c in r8["chunks"])
    assert all(np.array_equal(a, b) for a, b in zip(r3["chunks"][:2], r8["chunks"][:2]))
    assert all(not set(c) & set(r8["nonmembers"]) for c in r8["chunks"])


@pytest.mark.parametrize("ds", ["unsw", "cicids"])
def test_real_splits_fit(ds):
    """8 shadows of 18,000 rows on both datasets; the first three blocks equal those of the earlier 3-shadow
    setting (shadow runs sh0-sh2 trained before the change stay valid); no chunk touches the non-members."""
    cfg = load_defaults()["mia"]
    sp = PROJECT_ROOT / "splits"
    r = mia_rows(np.load(sp / f"{ds}_train_sub.npy"), np.load(sp / f"{ds}_unused.npy"), cfg["n_eval"], cfg["shadows"],
                 cfg["shadow_seed"])
    assert cfg["shadows"] == 8 and [len(c) for c in r["chunks"]] == [18000] * 8
    r3 = mia_rows(np.load(sp / f"{ds}_train_sub.npy"), np.load(sp / f"{ds}_unused.npy"), cfg["n_eval"], 3,
                  cfg["shadow_seed"])
    assert all(np.array_equal(a, b) for a, b in zip(r3["chunks"], r["chunks"][:3]))
    assert all(not set(c) & set(r["nonmembers"]) for c in r["chunks"])
