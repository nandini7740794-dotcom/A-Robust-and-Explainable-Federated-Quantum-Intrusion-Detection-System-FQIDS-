"""Tests for the S4 §20 gates (I11 step 9.7) on synthetic run folders."""
import json

import numpy as np
import pandas as pd
import yaml

from fqids.gates import check_gates


def make_run(root, exp, ds, seed, acc, eps=1.0, prob=None, n_params=98, bytes_ok=True):
    """A fake finished run folder."""
    d = root / f"{exp}_{ds}_{seed}_20261116-000000"
    d.mkdir()
    (d / "config.yaml").write_text(yaml.safe_dump({"run": {"exp": exp, "dataset": ds, "seed": seed, "epsilon": eps}}))
    (d / "metrics.json").write_text(json.dumps({"accuracy": acc, "n_params": n_params}))
    p = prob if prob is not None else np.random.default_rng(seed + hash(exp) % 1000).random(10)
    np.savez(d / "predictions.npz", y_prob=p)
    b = 4 * n_params * 2 if bytes_ok else 7
    pd.DataFrame({"n_participants": [2], "n_aborted": [0], "bytes": [b], "overhead": [56]}).to_csv(d / "per_round.csv", index=False)


def fired(df, gate):
    """Whether any row of ``gate`` fired."""
    return bool(df[df.gate == gate].fired.any())


def test_clean_runs_fire_nothing(tmp_path):
    """Plausible results: no gate fires; gates 5–7 report no_data."""
    for s in range(2):
        make_run(tmp_path, "main", "unsw", s, 0.80)
        make_run(tmp_path, "clf-xgb", "unsw", s, 0.85, eps=None)
        for eps, acc in ((0.5, 0.70), (4, 0.82), (8, 0.84)):
            make_run(tmp_path, f"dp-eps{eps}", "unsw", s, acc, eps=eps)
    df = check_gates(tmp_path, tmp_path)
    assert not df.fired.any()
    assert set(df[df.status == "no_data"].gate) >= {5, 6, 7}


def test_each_gate_fires(tmp_path):
    """QNN ≫ tree, UNSW > 0.95, CICIDS > 0.995, accuracy rising as ε falls, bad bytes, identical predictions."""
    same = np.linspace(0, 1, 10)
    make_run(tmp_path, "main", "unsw", 0, 0.97, prob=same)
    make_run(tmp_path, "clf-rf", "unsw", 0, 0.80, eps=None, prob=same)
    for eps, acc in ((0.5, 0.99), (4, 0.90), (8, 0.85)):
        make_run(tmp_path, f"dp-eps{eps}", "unsw", 0, acc, eps=eps)
    make_run(tmp_path, "main", "cicids", 0, 0.999, bytes_ok=False)
    pd.DataFrame({"dp": [1], "auc": [0.7]}).to_csv(tmp_path / "mia.csv", index=False)
    df = check_gates(tmp_path, tmp_path)
    for gate in (1, 2, 3, 4, 7, 8, 9):
        assert fired(df, gate), gate
