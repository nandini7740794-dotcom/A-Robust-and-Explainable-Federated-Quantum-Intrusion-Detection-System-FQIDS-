"""Tests for the federated client (I11 step 8.1)."""
import copy

import numpy as np
import torch

from fqids.fl.client import Client, flat_params, load_flat
from fqids.models.qnn import QNN


def client(n=80, k=4, seed=0, frac_pos=0.25):
    """A client with n rows in [0, π]^k and a minority of positives."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, np.pi, (n, k))
    y = (rng.random(n) < frac_pos).astype(int)
    return Client(0, X, y, QNN(k, rng=np.random.default_rng(seed)))


def test_prepare_counts():
    """prepare stores n_real (before) and n_aug (after SMOTE to ratio 1.0)."""
    c = client()
    n0 = len(c.y)
    log = c.prepare("smote", 1.0, np.random.default_rng(0))
    assert c.n_real == n0 and c.n_aug == len(c.y) > n0
    assert (c.y == 0).sum() == (c.y == 1).sum() and log["status"] == "resampled"


def test_starts_from_global_state():
    """Training with lr = 0 returns a zero update even if the local model was changed before."""
    c = client()
    c.prepare("none", 1.0, np.random.default_rng(0))
    glob = copy.deepcopy(c.model.state_dict())
    load_flat(c.model, flat_params(c.model) + 1.0)          # local model drifts
    upd = c.train(glob, 1, 0.0, 16, None, np.random.default_rng(0))
    assert upd.dtype == np.float32 and np.all(upd == 0)


def test_update_is_local_minus_global():
    """update == local weights after training − global weights; fresh Adam → repeatable."""
    c = client()
    c.prepare("none", 1.0, np.random.default_rng(0))
    glob = copy.deepcopy(c.model.state_dict())
    u1 = c.train(glob, 2, 0.05, 16, None, np.random.default_rng(1))
    local = flat_params(c.model)
    g = torch.cat([v.reshape(-1) for v in glob.values()]).numpy()
    assert np.allclose(u1, (local - g).astype(np.float32))
    u2 = c.train(glob, 2, 0.05, 16, None, np.random.default_rng(1))
    assert np.array_equal(u1, u2) and np.abs(u1).sum() > 0


def test_dp_training():
    """DP: ⌈1/q⌉ Poisson steps per epoch are counted; the update is finite."""
    c = client()
    c.prepare("class_weights", 1.0, np.random.default_rng(0))
    glob = copy.deepcopy(c.model.state_dict())
    C = c.clip_bound(glob)
    upd = c.train(glob, 2, 0.01, 16, {"C": C, "sigma": 1.0}, np.random.default_rng(0))
    assert c.dp_steps == 2 * int(np.ceil(c.n_aug / 16)) and np.isfinite(upd).all() and C > 0
