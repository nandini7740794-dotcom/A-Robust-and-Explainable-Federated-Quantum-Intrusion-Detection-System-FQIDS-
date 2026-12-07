"""Federated server loop (I11 step 8.2, S4 §9–10).

Per round: choose participants (dropout via rng) → per client: BB84 key (QKD rng; an
abort skips the client this round), local training, float32 bytes (4·n_params), AES-GCM
encrypt → decrypt → parse → FedAvg weighted by n_real → validation loss and accuracy →
one row of per_round.csv → early stopping on the validation loss (best.pt, last.pt).

``cfg["run"]`` holds the resolved settings: max_rounds, patience, local_epochs, lr, batch,
dropout, qkd (bool), epsilon (None = no DP), clip_mult, dataset (selects dp.clip_bound). QKD uses its own rng
(seed + qkd_offset), so turning QKD off does not change training when nothing aborts.
"""
import copy
import json
import time

import numpy as np
import pandas as pd
import torch

from fqids.fl.client import flat_params, load_flat
from fqids.privacy.accountant import sigma_for_epsilon, spent_epsilon, worst_case_steps
from fqids.privacy.aead import decrypt, encrypt
from fqids.privacy.qkd import bb84


def participants(n_clients, dropout, rng):
    """Indices of the clients present this round: round(dropout·n) clients absent at random."""
    absent = rng.choice(n_clients, size=round(dropout * n_clients), replace=False)
    return [i for i in range(n_clients) if i not in set(absent.tolist())]


def fedavg(global_vec, updates, weights):
    """global + Σ wᵢ·uᵢ / Σ wᵢ (unchanged when there are no updates)."""
    if not updates:
        return global_vec.copy()
    w = np.asarray(weights, dtype=float)
    avg = np.tensordot(w / w.sum(), np.stack(updates).astype(np.float64), axes=1)
    return global_vec + avg


def evaluate(model, X, y, threshold=0.5):
    """(BCE loss, accuracy) of ``model`` on (X, y)."""
    with torch.no_grad():
        p = model(torch.as_tensor(X, dtype=torch.float64))
        yt = torch.as_tensor(np.asarray(y), dtype=torch.float64)
        loss = torch.nn.functional.binary_cross_entropy(p, yt).item()
    return loss, float(((p.numpy() > threshold) == np.asarray(y)).mean())


def dp_setup(cfg, clients, global_state):
    """Per-client DP parameters {C, sigma, q} (None when DP is off).

    C = clip_mult · dp.clip_bound[run.dataset] (fixed C, manuscript Table 2 / Section 4.2); datasets without an
    entry (or no run.dataset) fall back to C = clip_mult · median per-sample gradient norm at the initial state.
    """
    run, eps = cfg["run"], cfg["run"]["epsilon"]
    if eps is None:
        return [None] * len(clients)
    fixed = cfg["dp"].get("clip_bound", {}).get(run.get("dataset"))
    out = []
    for c in clients:
        q = run["batch"] / c.n_aug
        steps = worst_case_steps(run["max_rounds"], run["local_epochs"], q)
        out.append({"C": run["clip_mult"] * (fixed if fixed is not None else c.clip_bound(global_state)),
                    "sigma": sigma_for_epsilon(eps, cfg["dp"]["delta"], q, steps), "q": q})
    return out


def secure_send(update, use_qkd, cfg, qkd_rng, t):
    """BB84 + AES-GCM round trip of a float32 update; returns (parsed update or None, info)."""
    payload = update.astype(np.float32).tobytes()
    info = {"bytes": len(payload), "overhead": 0, "qber": None, "key_rate": None, "aborted": False, "rekeyed": 0}
    if not use_qkd:
        return np.frombuffer(payload, dtype=np.float32), info
    q = cfg["qkd"]
    t0 = time.perf_counter()
    s = bb84(q["raw_qubits"], q["channel_flip"], 0.0, qkd_rng, q)
    rekey_limit = 0 if q.get("disable_rekey_for_repro") else q.get("rekey", 0)
    rekeyed = 0
    while s["aborted"] and s.get("abort_reason") == "too_short" and rekeyed < rekey_limit:
        s = bb84(q["raw_qubits"], q["channel_flip"], 0.0, qkd_rng, q)  # manuscript Table 14: re-key, abort if still short
        rekeyed += 1
    t["qkd"] += time.perf_counter() - t0
    info.update(qber=s["qber"], key_rate=s["key_rate"], aborted=s["aborted"], rekeyed=rekeyed)
    if s["aborted"]:
        return None, info
    t0 = time.perf_counter()
    blob = encrypt(s["key"], payload)
    received = decrypt(s["key"], blob)
    t["encrypt"] += time.perf_counter() - t0
    info["overhead"] = len(blob) - len(payload)
    return np.frombuffer(received, dtype=np.float32), info


def client_round(c, dp, global_state, cfg, rng, qkd_rng, t):
    """Train one client and send its update; returns (update or None, record)."""
    run = cfg["run"]
    t0 = time.perf_counter()
    upd = c.train(global_state, run["local_epochs"], run["lr"], run["batch"], dp, rng, run.get("prox_mu", 0.0))
    dt = time.perf_counter() - t0
    t["train"] += dt
    t["dp"] += dt if dp is not None else 0.0
    _, acc = evaluate(c.model, c.X[:c.n_real], c.y[:c.n_real])
    received, info = secure_send(upd, run["qkd"], cfg, qkd_rng, t)
    eps = None if dp is None else spent_epsilon(dp["sigma"], dp["q"], c.dp_steps, cfg["dp"]["delta"])
    rec = {"cid": c.cid, "acc": acc, "norm": float(np.linalg.norm(upd)), "eps": eps, **info}
    return received, rec


def round_row(rnd, val_loss, val_acc, recs, t, qgan_time):
    """One per_round.csv row."""
    sent = [r for r in recs if not r["aborted"]]
    eps = [r["eps"] for r in recs if r["eps"] is not None]
    return {"round": rnd, "val_loss": val_loss, "val_acc": val_acc,
            "n_participants": len(recs), "n_aborted": sum(r["aborted"] for r in recs),
            "n_rekeyed": sum(r["rekeyed"] for r in recs),
            "client_acc": json.dumps({r["cid"]: r["acc"] for r in recs}),
            "update_norms": json.dumps({r["cid"]: r["norm"] for r in recs}),
            "qber": json.dumps({r["cid"]: r["qber"] for r in recs}),
            "key_rate": json.dumps({r["cid"]: r["key_rate"] for r in recs}),
            "bytes": sum(r["bytes"] for r in sent), "overhead": sum(r["overhead"] for r in sent),
            "eps_spent_max": max(eps) if eps else None,
            "time_train_s": t["train"], "time_qgan_s": qgan_time, "time_dp_s": t["dp"],
            "time_qkd_s": t["qkd"], "time_encrypt_s": t["encrypt"], "time_aggregate_s": t["aggregate"]}


def run_federated(cfg, clients, Xv, yv, run_dir, seed):
    """Run FedAvg with early stopping; write per_round.csv, best.pt and last.pt to ``run_dir``.

    The initial global model is a copy of ``clients[0].model``. Returns a dict with the best
    state, the per-round table, the number of rounds and the best round.
    """
    run = cfg["run"]
    rng = np.random.default_rng(seed)
    qkd_rng = np.random.default_rng(seed + cfg["seeds"]["qkd_offset"])
    model = copy.deepcopy(clients[0].model)
    gvec = flat_params(model)
    dps = dp_setup(cfg, clients, copy.deepcopy(model.state_dict()))
    qgan_time = sum((c.prep_log or {}).get("time_s", 0.0) for c in clients)
    rows, best_loss, best_round, best_state, since = [], np.inf, 0, None, 0
    for rnd in range(1, run["max_rounds"] + 1):
        t = dict.fromkeys(("train", "dp", "qkd", "encrypt", "aggregate"), 0.0)
        gstate = copy.deepcopy(model.state_dict())
        updates, weights, recs = [], [], []
        for i in participants(len(clients), run["dropout"], rng):
            received, rec = client_round(clients[i], dps[i], gstate, cfg, rng, qkd_rng, t)
            recs.append(rec)
            if received is not None:
                updates.append(received)
                weights.append(clients[i].n_real)
        t0 = time.perf_counter()
        gvec = fedavg(gvec, updates, weights)
        load_flat(model, gvec)
        t["aggregate"] = time.perf_counter() - t0
        val_loss, val_acc = evaluate(model, Xv, yv)
        rows.append(round_row(rnd, val_loss, val_acc, recs, t, qgan_time if rnd == 1 else 0.0))
        pd.DataFrame(rows).to_csv(run_dir / "per_round.csv", index=False)
        torch.save(model.state_dict(), run_dir / "last.pt")
        if val_loss < best_loss:
            best_loss, best_round, best_state, since = val_loss, rnd, copy.deepcopy(model.state_dict()), 0
            torch.save(best_state, run_dir / "best.pt")
        else:
            since += 1
            if since >= run["patience"]:
                break
    return {"best_state": best_state, "per_round": pd.DataFrame(rows), "rounds": rnd,
            "best_round": best_round, "best_val_loss": best_loss}
