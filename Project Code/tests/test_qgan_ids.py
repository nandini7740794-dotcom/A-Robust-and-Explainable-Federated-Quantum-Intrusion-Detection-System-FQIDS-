"""Tests for the QGAN-IDS baseline [6] (I11 Phase 11.3)."""
import numpy as np
import torch

from fqids.models.baselines.qgan_ids import QGANGenerator, attack_score, train_qgan_ids


def test_generator_shape_range_and_params():
    """n outputs in [0, 1]; parameters = n (ZZ map angles) + 2·n·(reps + 1) (EfficientSU2, reps 9) = 6 + 120."""
    G = QGANGenerator(6, np.random.default_rng(0))
    out = G(torch.from_numpy(np.random.default_rng(1).normal(size=(5, 6))))
    assert out.shape == (5, 6) and float(out.min()) >= 0 and float(out.max()) <= 1
    assert G.n_params() == 6 + 2 * 6 * 10


def test_discriminator_separates_benign_from_shifted_rows():
    """After short training on benign rows, attack scores of far-away rows exceed those of benign rows."""
    rng = np.random.default_rng(0)
    benign = np.clip(rng.normal(0.3, 0.05, size=(256, 3)), 0, 1)
    attack = np.clip(rng.normal(0.85, 0.05, size=(256, 3)), 0, 1)
    G, D, hist = train_qgan_ids(benign, rng, epochs=3, batch=64)
    assert len(hist) == 3
    assert attack_score(D, attack).mean() > attack_score(D, benign).mean()
