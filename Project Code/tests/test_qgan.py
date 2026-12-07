"""Tests for the patch QGAN (I11 step 6.3)."""
import math

import numpy as np
import pytest

from fqids.config import load_defaults
from fqids.resample.qgan import PatchGenerator, qgan_resample, sample_qgan

CFG = load_defaults()


def pca_like(n_maj, n_min, k, seed=0):
    """Rows in [0, π]^k: majority around 1, minority around 2."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.uniform(0.5, 1.5, (n_maj, k)), rng.uniform(1.5, 2.5, (n_min, k))])
    return X, np.r_[np.zeros(n_maj, int), np.ones(n_min, int)]


@pytest.fixture(scope="module")
def run():
    """QGAN on 200 rows (130 majority / 70 minority), k = 6 (1 patch of q_G = 6), ratio 1.0, qgan.iterations."""
    X, y = pca_like(130, 70, 6)
    return X, y, qgan_resample(X, y, 1.0, np.random.default_rng(0))


def test_output_shape_and_range(run):
    """60 synthetic minority rows of k = 6 values within [0, π]; original rows first."""
    X, y, (X2, y2, w, log) = run
    synth = X2[len(X):]
    assert synth.shape == (60, 6)
    assert synth.min() >= 0.0 and synth.max() <= math.pi
    assert np.array_equal(X2[:len(X)], X) and (y2[len(y):] == 1).all() and isinstance(w, PatchGenerator)
    assert log["status"] == "resampled" and log["n_synthetic"] == 60


def test_losses_finite_and_logged(run):
    """One loss record per iteration (qgan.iterations = 300), all finite."""
    log = run[2][3]
    assert CFG["qgan"]["iterations"] == 300 and len(log["losses"]) == 300
    assert all(np.isfinite([e["loss_d"], e["loss_g"]]).all() for e in log["losses"])


def test_generator_patches_and_range():
    """k = 17 → 5 patches; 200 samples are (200, 17) within [0, π]."""
    G = PatchGenerator(17, 4, 3, 0.1, np.random.default_rng(0))
    assert G.n_patches == 5
    out = sample_qgan(G, 200, np.random.default_rng(1))
    assert out.shape == (200, 17) and out.min() >= 0.0 and out.max() <= math.pi


def test_rules():
    """Fewer than 50 minority rows → too_few; ratio met → already_balanced."""
    X, y = pca_like(150, 49, 4)
    assert qgan_resample(X, y, 1.0, np.random.default_rng(0))[3]["status"] == "too_few"
    X, y = pca_like(100, 60, 4)
    assert qgan_resample(X, y, 0.5, np.random.default_rng(0))[3]["status"] == "already_balanced"


@pytest.mark.parametrize("k,patches,params", [(30, 5, 90), (16, 3, 54)])
def test_paper_table2_generator_size(k, patches, params):
    """Table 2 / Table 24: q_G = 6, L_G = 3 → 5 patches / 90 params (k = 30), 3 / 54 (k = 16)."""
    q = CFG["qgan"]
    G = PatchGenerator(k, q["qubits"], q["layers"], 0.1, np.random.default_rng(0), q["rotations"])
    assert G.n_patches == patches and G.w.numel() == params
