"""Tests for the federated server (I11 step 8.2): synthetic data, 3 clients, 2 rounds."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from fqids.config import load_defaults
from fqids.fl.client import Client, flat_params
from fqids.fl.server import dp_setup, fedavg, run_federated

COLUMNS = ["round", "val_loss", "val_acc", "n_participants", "n_aborted", "n_rekeyed", "client_acc", "update_norms",
           "qber", "key_rate", "bytes", "overhead", "eps_spent_max", "time_train_s", "time_qgan_s",
           "time_dp_s", "time_qkd_s", "time_encrypt_s", "time_aggregate_s"]


def make_cfg(qkd=True, epsilon=None, flip=None):
    """Defaults plus a small resolved run block (2 rounds, E = 1)."""
    cfg = load_defaults()
    s = cfg["smoke"]
    cfg["run"] = {"max_rounds": 2, "patience": cfg["fl"]["patience"], "local_epochs": 1, "lr": s["lr"],
                  "batch": s["batch"], "dropout": 0.0, "qkd": qkd, "epsilon": epsilon,
                  "clip_mult": s["clip_mult"]}
    if flip is not None:
        cfg["qkd"]["channel_flip"] = flip
    return cfg


def make_clients(k=4, n=120, seed=0):
    """3 clients on synthetic data, all models with the same initial weights."""
    from fqids.models.qnn import QNN
    rng = np.random.default_rng(seed)
    base = QNN(k, rng=np.random.default_rng(seed))
    out = []
    for cid in range(3):
        X = rng.uniform(0, np.pi, (n, k))
        c = Client(cid, X, (X[:, 0] > np.pi / 2).astype(int), copy.deepcopy(base))
        c.prepare("none", 1.0, rng)
        out.append(c)
    return out


def val_data(k=4):
    """Synthetic validation set."""
    X = np.random.default_rng(9).uniform(0, np.pi, (100, k))
    return X, (X[:, 0] > np.pi / 2).astype(int)


def test_clients_start_from_global(tmp_path):
    """In every round each client's model equals the current global model right after loading."""
    clients, cfg = make_clients(), make_cfg()
    seen = []
    for c in clients:
        orig = c.model.load_state_dict

        def spy(state, _orig=orig, _c=c):
            out = _orig(state)
            seen.append(flat_params(_c.model).copy())
            return out
        c.model.load_state_dict = spy
    init = flat_params(clients[0].model)
    res = run_federated(cfg, clients, *val_data(), tmp_path, seed=0)
    assert len(seen) == 6
    for a in seen[:3]:
        assert np.array_equal(a, init)
    g1 = seen[3]
    assert all(np.array_equal(a, g1) for a in seen[3:]) and not np.array_equal(g1, init)
    assert res["rounds"] == 2


def test_fedavg_identical_updates():
    """Identical updates → FedAvg adds exactly that update, whatever the weights."""
    g, u = np.zeros(5), np.arange(5, dtype=np.float32)
    assert np.allclose(fedavg(g, [u, u, u], [10, 200, 3]), u)
    assert np.allclose(fedavg(g, [u, 3 * u], [1, 1]), 2 * u)
    assert np.array_equal(fedavg(g, [], []), g)


def test_columns_and_files(tmp_path):
    """per_round.csv has every column; best.pt and last.pt exist; bytes = 4·n_params per client."""
    clients, cfg = make_clients(), make_cfg()
    run_federated(cfg, clients, *val_data(), tmp_path, seed=0)
    df = pd.read_csv(tmp_path / "per_round.csv")
    assert list(df.columns) == COLUMNS and len(df) == 2
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    n_sent = df["n_participants"] - df["n_aborted"]
    assert (df["bytes"] == n_sent * 4 * clients[0].model.n_params()).all()
    assert (df["overhead"] == n_sent * 28).all()


def test_disable_rekey_never_rekeys(tmp_path):
    """disable_rekey_for_repro forces n_rekeyed = 0 in federated rounds."""
    cfg = make_cfg(qkd=True)
    cfg["qkd"]["disable_rekey_for_repro"] = True
    run_federated(cfg, make_clients(), *val_data(), tmp_path, seed=0)
    assert pd.read_csv(tmp_path / "per_round.csv")["n_rekeyed"].sum() == 0


def test_qkd_on_off_identical_without_aborts(tmp_path):
    """With no QKD aborts (channel flip 0), QKD on and off give identical final weights."""
    on = run_federated(make_cfg(qkd=True, flip=0.0), make_clients(), *val_data(), tmp_path, seed=0)
    (tmp_path / "off").mkdir()
    off = run_federated(make_cfg(qkd=False), make_clients(), *val_data(), tmp_path / "off", seed=0)
    assert on["per_round"]["n_aborted"].sum() == 0
    for key in on["best_state"]:
        assert torch.equal(on["best_state"][key], off["best_state"][key])


def test_dp_run(tmp_path):
    """A DP run (ε = 1) logs a spent ε ≤ 1."""
    res = run_federated(make_cfg(epsilon=1.0), make_clients(), *val_data(), tmp_path, seed=0)
    eps = res["per_round"]["eps_spent_max"]
    assert eps.notna().all() and (eps <= 1.0 + 1e-3).all() and eps.is_monotonic_increasing


def test_dp_fixed_clip_bound():
    """C = clip_mult · dp.clip_bound[dataset]; without a dataset entry C = clip_mult · median gradient norm."""
    clients = make_clients()
    state = copy.deepcopy(clients[0].model.state_dict())
    cfg = make_cfg(epsilon=1.0)
    for ds, mult in (("unsw", 1.0), ("cicids", 2.0)):
        cfg["run"].update(dataset=ds, clip_mult=mult)
        assert all(d["C"] == pytest.approx(mult * cfg["dp"]["clip_bound"][ds]) for d in dp_setup(cfg, clients, state))
    cfg["run"].update(dataset="none", clip_mult=1.0)
    assert [d["C"] for d in dp_setup(cfg, clients, state)] == pytest.approx([c.clip_bound(state) for c in clients])
