"""Tests for CTGAN oversampling (I11 step 6.2)."""
import numpy as np
import pytest

from fqids.resample.ctgan_gen import ctgan_resample


def pca_like(n_maj, n_min, k=4, seed=0):
    """Rows in [0, π]^k: majority around 1, minority around 2."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.uniform(0.5, 1.5, (n_maj, k)), rng.uniform(1.5, 2.5, (n_min, k))])
    return X, np.r_[np.zeros(n_maj, int), np.ones(n_min, int)]


@pytest.fixture(scope="module")
def result():
    """CTGAN on 200 rows: 150 majority, 50 minority, ratio 1.0 (300 epochs)."""
    X, y = pca_like(150, 50)
    return X, y, ctgan_resample(X, y, 1.0, np.random.default_rng(0))


def test_shape_and_range(result):
    """Output has k columns, 100 synthetic minority rows, all within [0, π]."""
    X, y, (X2, y2, w, log) = result
    assert X2.shape == (300, 4) and len(y2) == 300
    assert X2.min() >= 0.0 and X2.max() <= np.pi
    assert (y2[200:] == 1).all() and (y2 == 0).sum() == (y2 == 1).sum()
    assert np.array_equal(X2[:200], X) and w is None
    assert log["status"] == "resampled" and log["n_synthetic"] == 100


def test_rules():
    """Fewer than 50 minority rows → too_few; ratio already met → already_balanced."""
    X, y = pca_like(150, 49)
    assert ctgan_resample(X, y, 1.0, np.random.default_rng(0))[3]["status"] == "too_few"
    X, y = pca_like(100, 60)
    out = ctgan_resample(X, y, 0.5, np.random.default_rng(0))
    assert out[3]["status"] == "already_balanced" and np.array_equal(out[0], X)


def test_deterministic_and_isolated(result):
    """Same rng seed → identical synthetic rows; the global numpy/torch RNG states are untouched."""
    import torch
    X, y, (X2, _, _, _) = result
    np.random.seed(123)
    torch.manual_seed(123)
    np_state, torch_state = np.random.get_state()[1].copy(), torch.get_rng_state().clone()
    again = ctgan_resample(X, y, 1.0, np.random.default_rng(0))[0]
    assert np.array_equal(again, X2)
    assert np.array_equal(np.random.get_state()[1], np_state)
    assert torch.equal(torch.get_rng_state(), torch_state)
